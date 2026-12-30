//! Pure-Rust, `wasm32`-compatible post-quantum zero-knowledge cryptography for Cozy Studio.
//!
//! Cryptographic primitives (strictly zero ECC, zero hand-rolled crypto):
//! - Key encapsulation: NIST FIPS 203 `ML-KEM-1024` (`ml-kem`)
//! - Digital signatures: NIST FIPS 204 `ML-DSA-65` (`ml-dsa`)
//! - Authenticated encryption: `AES-256-GCM` (`aes-gcm`)
//! - Password KDF: `Argon2id` v19 (`argon2`, browser-safe default `64 MiB, t=4, p=1`)
//! - Key derivation: `HKDF-SHA256` (`hkdf` + `sha2`)
//!
//! All secret material is zeroized on drop and redacted in `Debug` output. Wire formats are
//! interoperable byte-for-byte with native `aws-lc-rs` (`ML_KEM_1024`, `ML_DSA_65`) and
//! `project-vault`'s `cozy1-...` 256-bit recovery key encoding.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod auth;
pub mod bundle;
pub mod recovery;
pub mod store_unwrap;
#[cfg(feature = "wasm")]
pub mod wasm;

use std::fmt;

use zeroize::{Zeroize as _, ZeroizeOnDrop, Zeroizing};

/// FIPS 204 `ML-DSA-65` deterministic keypair seed length in bytes.
pub const ML_DSA_65_SEED_BYTES: usize = 32;
/// FIPS 204 `ML-DSA-65` raw verifying (public) key length in bytes.
pub const ML_DSA_65_PUBLIC_KEY_BYTES: usize = 1952;
/// FIPS 204 `ML-DSA-65` raw signature length in bytes.
pub const ML_DSA_65_SIGNATURE_BYTES: usize = 3309;

/// FIPS 203 `ML-KEM-1024` deterministic keypair seed length in bytes (`d || z`).
pub const ML_KEM_1024_SEED_BYTES: usize = 64;
/// FIPS 203 `ML-KEM-1024` raw encapsulation (public) key length in bytes.
pub const ML_KEM_1024_PUBLIC_KEY_BYTES: usize = 1568;
/// FIPS 203 `ML-KEM-1024` ciphertext length in bytes.
pub const ML_KEM_1024_CIPHERTEXT_BYTES: usize = 1568;
/// FIPS 203 `ML-KEM-1024` shared secret length in bytes.
pub const ML_KEM_1024_SHARED_SECRET_BYTES: usize = 32;

/// `AES-256-GCM` symmetric key length in bytes.
pub const AES_256_GCM_KEY_BYTES: usize = 32;
/// `AES-256-GCM` nonce length in bytes.
pub const AES_256_GCM_NONCE_BYTES: usize = 12;
/// `AES-256-GCM` authentication tag length in bytes.
pub const AES_256_GCM_TAG_BYTES: usize = 16;

/// Redacted error type: intentionally never contains credentials, key bytes, or plaintext.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid format: {0}")]
    Format(&'static str),
    #[error("unsupported bundle or envelope version or cipher suite")]
    Unsupported,
    #[error("passphrase must not be empty")]
    EmptyPassphrase,
    #[error("invalid recovery key format or checksum")]
    InvalidRecoveryKey,
    #[error("credential failed to unlock owner bundle")]
    Unlock,
    #[error("key derivation failed")]
    Kdf,
    #[error("authenticated encryption failed")]
    Encrypt,
    #[error("store key unwrap or re-encapsulation failed")]
    Unwrap,
    #[error("invalid ML-DSA-65 public key")]
    InvalidDsaPublicKey,
    #[error("ML-DSA-65 signing failed")]
    SigningFailed,
    #[error("ML-DSA-65 signature verification failed")]
    InvalidSignature,
    #[error("invalid ML-KEM-1024 public key")]
    InvalidKemPublicKey,
    #[error("invalid ML-KEM-1024 ciphertext")]
    InvalidKemCiphertext,
    #[error("could not obtain cryptographically secure randomness")]
    Random,
}

/// Crate result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// Owned, Debug-redacted, zeroizing UTF-8 secret string.
#[derive(Clone)]
pub struct SecretString(Zeroizing<String>);

impl ZeroizeOnDrop for SecretString {}

impl SecretString {
    /// Wraps an owned string in a zeroizing secret container.
    pub fn new(value: impl Into<String>) -> Self {
        Self(Zeroizing::new(value.into()))
    }

    /// Exposes the underlying secret string slice.
    pub fn expose_secret(&self) -> &str {
        self.0.as_str()
    }
}

impl From<String> for SecretString {
    fn from(value: String) -> Self {
        Self(Zeroizing::new(value))
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}

pub(crate) fn fill_random(dest: &mut [u8]) -> Result<()> {
    getrandom::fill(dest).map_err(|_| Error::Random)
}

pub(crate) fn aes_256_gcm_encrypt(
    key: &[u8; AES_256_GCM_KEY_BYTES],
    nonce: &[u8; AES_256_GCM_NONCE_BYTES],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>> {
    use aes_gcm::{
        Aes256Gcm, Nonce,
        aead::{Aead, KeyInit, Payload},
    };
    let cipher = Aes256Gcm::new(key.into());
    let nonce = Nonce::from(*nonce);
    cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| Error::Encrypt)
}

pub(crate) fn aes_256_gcm_decrypt(
    key: &[u8; AES_256_GCM_KEY_BYTES],
    nonce: &[u8; AES_256_GCM_NONCE_BYTES],
    aad: &[u8],
    ciphertext: &[u8],
    on_auth_error: Error,
) -> Result<Zeroizing<Vec<u8>>> {
    use aes_gcm::{
        Aes256Gcm, Nonce,
        aead::{Aead, KeyInit, Payload},
    };
    let cipher = Aes256Gcm::new(key.into());
    let nonce = Nonce::from(*nonce);
    cipher
        .decrypt(
            &nonce,
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map(Zeroizing::new)
        .map_err(|_| on_auth_error)
}

pub(crate) fn hkdf_sha256_32(
    ikm: &[u8],
    salt: &[u8],
    info: &[u8],
) -> Result<Zeroizing<[u8; 32]>> {
    let (mut prk, hk) = hkdf::Hkdf::<sha2::Sha256>::extract(Some(salt), ikm);
    let mut okm = Zeroizing::new([0u8; 32]);
    let res = hk.expand(info, &mut *okm);
    prk.zeroize();
    res.map_err(|_| Error::Kdf)?;
    Ok(okm)
}

pub use auth::{
    ML_DSA_65_KEY_ID_PREFIX, SESSION_POP_CHALLENGE_BYTES, SESSION_POP_DOMAIN,
    dsa_public_key_from_seed, mldsa65_key_id, session_challenge_transcript,
    sign_session_challenge, verify_session_challenge,
};
pub use bundle::{
    Argon2Params, BundleCredential, DEFAULT_ARGON2_ITERATIONS, DEFAULT_ARGON2_LANES,
    DEFAULT_ARGON2_MEMORY_KIB, MAX_ARGON2_ITERATIONS, MAX_ARGON2_LANES, MAX_ARGON2_MEMORY_KIB,
    MAX_OWNER_BUNDLE_BYTES, MIN_ARGON2_ITERATIONS, MIN_ARGON2_LANES, MIN_ARGON2_MEMORY_KIB,
    OWNER_BUNDLE_AAD_DOMAIN, OWNER_BUNDLE_FILE, OWNER_BUNDLE_SUITE, OWNER_BUNDLE_VERSION,
    OwnerBundleFile, OwnerBundlePlaintext, OwnerKeys, WORKSPACE_RECOVERY_INFO, WrappedSlot,
    create_bundle, create_bundle_with_params, kem_public_key_from_seed, rotate_passphrase,
    rotate_passphrase_with_params, rotate_recovery_key, unlock_with_passphrase,
    unlock_with_recovery,
};
pub use recovery::{RECOVERY_PREFIX, RecoveryKey, RecoverySecret};
pub use store_unwrap::{
    EphemeralStoreOpen, STORE_KEY_BYTES, StoreKey, StoreKeyContext, WrappedStoreSlot,
    decapsulate_ephemeral_store_open, decapsulate_ephemeral_store_open_with_shared_secret,
    encapsulate_store_key_for_vm, mlkem1024_decapsulate, mlkem1024_encapsulate,
    unwrap_and_reencapsulate_store_key, unwrap_store_key, wrap_store_key_for_owner,
    wrap_store_key_with_shared_secret,
};
