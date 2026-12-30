//! 256-bit `cozy1-...` recovery key encoding and verification.
//!
//! Wire-compatible with `project-vault::RecoverySecret`:
//! - Canonical encoding: `cozy1-<8×8 lowercase hex>-<8 hex checksum>`
//! - Checksum: first 4 bytes of `SHA-256("cozy-project-recovery-v1\0" || raw_32_bytes)`
//! - Parser accepts uppercase/lowercase hex, optional `-` separators, and ASCII whitespace.
use std::fmt;

use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq as _;
use zeroize::{ZeroizeOnDrop, Zeroizing};

use crate::{Error, Result, fill_random};

/// Prefix shared with `project-vault::RecoverySecret`.
pub const RECOVERY_PREFIX: &str = "cozy1";

const RECOVERY_CHECKSUM_DOMAIN: &[u8] = b"cozy-project-recovery-v1\0";

/// Alias matching `project-vault`'s naming convention.
pub type RecoverySecret = RecoveryKey;

/// A validated 256-bit recovery key with transcription checksum.
///
/// Redacts `Debug`, never implements `Serialize`, and zeroizes both raw bytes and formatted text
/// on drop.
#[derive(Clone)]
pub struct RecoveryKey {
    bytes: Zeroizing<[u8; 32]>,
    formatted: Zeroizing<String>,
}

impl ZeroizeOnDrop for RecoveryKey {}

impl fmt::Debug for RecoveryKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RecoveryKey([REDACTED])")
    }
}

impl RecoveryKey {
    /// Generates a fresh 256-bit recovery key from OS/WebCrypto CSPRNG.
    pub fn generate() -> Result<Self> {
        let mut raw = Zeroizing::new([0u8; 32]);
        fill_random(&mut *raw)?;
        Ok(Self::from_bytes(*raw))
    }

    /// Constructs a canonical [`RecoveryKey`] from 32 raw secret bytes.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        let formatted = format_recovery(&bytes);
        Self {
            bytes: Zeroizing::new(bytes),
            formatted: Zeroizing::new(formatted),
        }
    }

    /// Parses and validates a saved `cozy1-...` recovery key, accepting case differences,
    /// hyphenation, and presentation whitespace.
    pub fn parse(input: &str) -> Result<Self> {
        if input.len() > 512 {
            return Err(Error::InvalidRecoveryKey);
        }
        let mut compact = Zeroizing::new(String::with_capacity(77));
        for ch in input.chars() {
            if !ch.is_ascii() {
                return Err(Error::InvalidRecoveryKey);
            }
            if !ch.is_ascii_whitespace() && ch != '-' {
                if compact.len() >= 77 {
                    return Err(Error::InvalidRecoveryKey);
                }
                compact.push(ch.to_ascii_lowercase());
            }
        }
        let Some(body) = compact.strip_prefix(RECOVERY_PREFIX) else {
            return Err(Error::InvalidRecoveryKey);
        };
        if body.len() != 72 {
            return Err(Error::InvalidRecoveryKey);
        }
        let decoded_secret =
            Zeroizing::new(hex::decode(&body[..64]).map_err(|_| Error::InvalidRecoveryKey)?);
        let decoded_checksum =
            hex::decode(&body[64..]).map_err(|_| Error::InvalidRecoveryKey)?;
        let raw: [u8; 32] = decoded_secret
            .as_slice()
            .try_into()
            .map_err(|_| Error::InvalidRecoveryKey)?;
        let expected_checksum = recovery_checksum_bytes(&raw);
        if decoded_checksum.len() != 4 || !bool::from(decoded_checksum.ct_eq(&expected_checksum)) {
            return Err(Error::InvalidRecoveryKey);
        }
        Ok(Self::from_bytes(raw))
    }

    /// Explicit disclosure of the canonical `cozy1-...` string for the one-time user backup flow.
    pub fn expose(&self) -> &str {
        self.formatted.as_str()
    }

    /// Exposes the raw 32-byte 256-bit recovery secret for key derivation.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }
}

fn recovery_checksum_bytes(bytes: &[u8; 32]) -> [u8; 4] {
    let mut hash = Sha256::new();
    hash.update(RECOVERY_CHECKSUM_DOMAIN);
    hash.update(bytes);
    let digest = hash.finalize();
    let mut out = [0u8; 4];
    out.copy_from_slice(&digest[..4]);
    out
}

fn format_recovery(bytes: &[u8; 32]) -> String {
    let encoded = Zeroizing::new(hex::encode(bytes));
    let checksum = hex::encode(recovery_checksum_bytes(bytes));
    let mut text = String::with_capacity(86);
    text.push_str(RECOVERY_PREFIX);
    for group in encoded.as_bytes().chunks(8) {
        text.push('-');
        for byte in group {
            text.push(char::from(*byte));
        }
    }
    text.push('-');
    text.push_str(&checksum);
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_key_generate_parse_and_reject_corruption() {
        let key = RecoveryKey::generate().unwrap();
        assert!(key.expose().starts_with("cozy1-"));
        assert_eq!(key.expose().len(), 86);
        assert_eq!(format!("{key:?}"), "RecoveryKey([REDACTED])");

        // Round-trip canonical, uppercase, and whitespace-padded forms.
        let reparsed = RecoveryKey::parse(key.expose()).unwrap();
        assert_eq!(reparsed.as_bytes(), key.as_bytes());
        assert_eq!(reparsed.expose(), key.expose());

        let upper_spaced = format!("  {} \n", key.expose().to_ascii_uppercase().replace('-', " "));
        let reparsed_upper = RecoveryKey::parse(&upper_spaced).unwrap();
        assert_eq!(reparsed_upper.as_bytes(), key.as_bytes());

        // Single-nibble flip in secret or checksum fails closed.
        let mut tampered = key.expose().as_bytes().to_vec();
        tampered[10] = if tampered[10] == b'0' { b'1' } else { b'0' };
        assert_eq!(
            RecoveryKey::parse(std::str::from_utf8(&tampered).unwrap()).unwrap_err(),
            Error::InvalidRecoveryKey
        );

        let mut bad_cksum = key.expose().as_bytes().to_vec();
        let last = bad_cksum.len() - 1;
        bad_cksum[last] = if bad_cksum[last] == b'a' { b'b' } else { b'a' };
        assert_eq!(
            RecoveryKey::parse(std::str::from_utf8(&bad_cksum).unwrap()).unwrap_err(),
            Error::InvalidRecoveryKey
        );

        // Wrong prefix / non-ASCII / truncated inputs fail closed.
        assert_eq!(
            RecoveryKey::parse(&key.expose().replacen("cozy1", "cozy2", 1)).unwrap_err(),
            Error::InvalidRecoveryKey
        );
        assert_eq!(
            RecoveryKey::parse("cozy1-deadbeef").unwrap_err(),
            Error::InvalidRecoveryKey
        );
        assert_eq!(
            RecoveryKey::parse("cozy1-\u{00e9}").unwrap_err(),
            Error::InvalidRecoveryKey
        );
    }
}
