//! NIST FIPS 204 `ML-DSA-65` session proof-of-possession challenge signing and verification.
//!
//! Domain-separated transcript:
//! `"cozy.studio.session/1\0" || fqdn || "\0" || machine_identity_fp || "\0" || challenge_32b`
//!
//! Pure FIPS 204 `ML-DSA-65` with empty context (`ctx = b""`), matching `aws-lc-rs::signature::ML_DSA_65`
//! and `api::machine::capability::MlDsa65Keypair` byte-for-byte.
use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, Keypair as _, MlDsa65, Seed, Signature, SigningKey,
    VerifyingKey,
};
use sha2::{Digest, Sha256};
use zeroize::Zeroize as _;

use crate::{
    Error, ML_DSA_65_PUBLIC_KEY_BYTES, ML_DSA_65_SEED_BYTES, ML_DSA_65_SIGNATURE_BYTES, Result,
};

/// Domain separator prefix for Studio session proof-of-possession signatures.
pub const SESSION_POP_DOMAIN: &[u8] = b"cozy.studio.session/1\0";
/// Required challenge nonce length in bytes.
pub const SESSION_POP_CHALLENGE_BYTES: usize = 32;
/// Key-ID prefix matching `api::machine::capability::ML_DSA_65_KEY_ID_PREFIX`.
pub const ML_DSA_65_KEY_ID_PREFIX: &str = "mldsa65:";

const MAX_FQDN_BYTES: usize = 253;
const MAX_LABEL_BYTES: usize = 63;
const MAX_FINGERPRINT_BYTES: usize = 256;

/// Deterministically derives the raw 1952-byte FIPS 204 `ML-DSA-65` verifying key from a 32-byte
/// seed (`xi`).
pub fn dsa_public_key_from_seed(dsa_seed: &[u8; ML_DSA_65_SEED_BYTES]) -> Vec<u8> {
    let mut seed = Seed::from(*dsa_seed);
    let sk = SigningKey::<MlDsa65>::from_seed(&seed);
    seed.zeroize();
    let encoded = sk.verifying_key().encode();
    encoded.as_slice().to_vec()
}

/// Computes the compact `ML-DSA-65` key identifier `"mldsa65:" + hex(sha256(pk))[..16]`,
/// matching `api::machine::capability::mldsa65_key_id`.
pub fn mldsa65_key_id(public_key_bytes: &[u8]) -> Result<String> {
    if public_key_bytes.len() != ML_DSA_65_PUBLIC_KEY_BYTES {
        return Err(Error::InvalidDsaPublicKey);
    }
    let digest = Sha256::digest(public_key_bytes);
    Ok(format!("{ML_DSA_65_KEY_ID_PREFIX}{}", hex::encode(&digest[..8])))
}

/// Validates inputs and builds the canonical domain-separated session PoP transcript:
/// `"cozy.studio.session/1\0" || fqdn || "\0" || machine_identity_fp || "\0" || challenge_32b`.
pub fn session_challenge_transcript(
    fqdn: &str,
    machine_identity_fp: &str,
    challenge: &[u8],
) -> Result<Vec<u8>> {
    validate_fqdn(fqdn)?;
    validate_machine_identity_fp(machine_identity_fp)?;
    if challenge.len() != SESSION_POP_CHALLENGE_BYTES {
        return Err(Error::Format("session challenge must be exactly 32 bytes"));
    }
    let mut transcript = Vec::with_capacity(
        SESSION_POP_DOMAIN.len()
            + fqdn.len()
            + 1
            + machine_identity_fp.len()
            + 1
            + SESSION_POP_CHALLENGE_BYTES,
    );
    transcript.extend_from_slice(SESSION_POP_DOMAIN);
    transcript.extend_from_slice(fqdn.as_bytes());
    transcript.push(0);
    transcript.extend_from_slice(machine_identity_fp.as_bytes());
    transcript.push(0);
    transcript.extend_from_slice(challenge);
    Ok(transcript)
}

/// Signs a Studio session PoP challenge using NIST FIPS 204 hedged randomized `ML-DSA-65`
/// (`ctx = b""`) derived deterministically from `dsa_seed`.
pub fn sign_session_challenge(
    dsa_seed: &[u8; ML_DSA_65_SEED_BYTES],
    fqdn: &str,
    machine_identity_fp: &str,
    challenge: &[u8],
) -> Result<Vec<u8>> {
    let transcript = session_challenge_transcript(fqdn, machine_identity_fp, challenge)?;
    let mut seed = Seed::from(*dsa_seed);
    let sk = SigningKey::<MlDsa65>::from_seed(&seed);
    seed.zeroize();
    let signature = sk
        .expanded_key()
        .sign_randomized(&transcript, &[], &mut getrandom::SysRng)
        .map_err(|_| Error::SigningFailed)?;
    let encoded = signature.encode();
    debug_assert_eq!(encoded.len(), ML_DSA_65_SIGNATURE_BYTES);
    Ok(encoded.as_slice().to_vec())
}

/// Strictly verifies a FIPS 204 `ML-DSA-65` (`ctx = b""`) Studio session PoP signature.
pub fn verify_session_challenge(
    public_key_bytes: &[u8],
    fqdn: &str,
    machine_identity_fp: &str,
    challenge: &[u8],
    sig: &[u8],
) -> Result<()> {
    let transcript = session_challenge_transcript(fqdn, machine_identity_fp, challenge)?;
    let pk_encoded: &EncodedVerifyingKey<MlDsa65> = public_key_bytes
        .try_into()
        .map_err(|_| Error::InvalidDsaPublicKey)?;
    let sig_encoded: &EncodedSignature<MlDsa65> = sig
        .try_into()
        .map_err(|_| Error::InvalidSignature)?;
    let vk = VerifyingKey::<MlDsa65>::decode(pk_encoded);
    let signature = Signature::<MlDsa65>::decode(sig_encoded).ok_or(Error::InvalidSignature)?;
    if vk.verify_with_context(&transcript, &[], &signature) {
        Ok(())
    } else {
        Err(Error::InvalidSignature)
    }
}

pub(crate) fn validate_fqdn(fqdn: &str) -> Result<()> {
    if fqdn.is_empty() || fqdn.len() > MAX_FQDN_BYTES {
        return Err(Error::Format("fqdn must be non-empty and at most 253 bytes"));
    }
    if fqdn.starts_with('.') || fqdn.ends_with('.') {
        return Err(Error::Format("fqdn must not start or end with a dot"));
    }
    for label in fqdn.split('.') {
        if label.is_empty() || label.len() > MAX_LABEL_BYTES {
            return Err(Error::Format("fqdn contains an invalid DNS label"));
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err(Error::Format("fqdn label must not start or end with a hyphen"));
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(Error::Format("fqdn must be lowercase ASCII DNS hostname"));
        }
    }
    Ok(())
}

pub(crate) fn validate_machine_identity_fp(fp: &str) -> Result<()> {
    if fp.is_empty() || fp.len() > MAX_FINGERPRINT_BYTES {
        return Err(Error::Format(
            "machine_identity_fp must be non-empty and at most 256 bytes",
        ));
    }
    if !fp
        .bytes()
        .all(|b| b.is_ascii_graphic())
    {
        return Err(Error::Format(
            "machine_identity_fp must contain printable ASCII without whitespace or NUL",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_pop_domain_separation_and_input_validation() {
        let seed = [0x42u8; 32];
        let pk = dsa_public_key_from_seed(&seed);
        assert_eq!(pk.len(), ML_DSA_65_PUBLIC_KEY_BYTES);
        let key_id = mldsa65_key_id(&pk).unwrap();
        assert!(key_id.starts_with(ML_DSA_65_KEY_ID_PREFIX));
        assert_eq!(key_id.len(), ML_DSA_65_KEY_ID_PREFIX.len() + 16);

        let fqdn = "alpha-01.cozyvm.net";
        let fp = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let challenge = [0xABu8; 32];

        let sig = sign_session_challenge(&seed, fqdn, fp, &challenge).unwrap();
        assert_eq!(sig.len(), ML_DSA_65_SIGNATURE_BYTES);
        verify_session_challenge(&pk, fqdn, fp, &challenge, &sig).unwrap();

        // Wrong fqdn, wrong fingerprint, wrong challenge, tampered signature, wrong key all fail.
        assert_eq!(
            verify_session_challenge(&pk, "beta-02.cozyvm.net", fp, &challenge, &sig).unwrap_err(),
            Error::InvalidSignature
        );
        assert_eq!(
            verify_session_challenge(&pk, fqdn, "sha256:ffffffff", &challenge, &sig).unwrap_err(),
            Error::InvalidSignature
        );
        let mut wrong_challenge = challenge;
        wrong_challenge[0] ^= 1;
        assert_eq!(
            verify_session_challenge(&pk, fqdn, fp, &wrong_challenge, &sig).unwrap_err(),
            Error::InvalidSignature
        );
        let mut tampered_sig = sig.clone();
        tampered_sig[17] ^= 0x80;
        assert_eq!(
            verify_session_challenge(&pk, fqdn, fp, &challenge, &tampered_sig).unwrap_err(),
            Error::InvalidSignature
        );
        let other_pk = dsa_public_key_from_seed(&[0x43u8; 32]);
        assert_eq!(
            verify_session_challenge(&other_pk, fqdn, fp, &challenge, &sig).unwrap_err(),
            Error::InvalidSignature
        );

        // Input validation rejects uppercase/empty/malformed fqdn, NUL/space fp, and non-32B challenge.
        for bad_fqdn in ["", "Alpha.cozyvm.net", ".a.net", "a..b.net", "-a.net", "a.net:8443", "a\0b.net"] {
            assert!(matches!(
                sign_session_challenge(&seed, bad_fqdn, fp, &challenge),
                Err(Error::Format(_))
            ));
        }
        for bad_fp in ["", "sha256:abc def", "sha256:abc\0def", "sha256:abc\n"] {
            assert!(matches!(
                sign_session_challenge(&seed, fqdn, bad_fp, &challenge),
                Err(Error::Format(_))
            ));
        }
        assert!(matches!(
            sign_session_challenge(&seed, fqdn, fp, &[0u8; 31]),
            Err(Error::Format(_))
        ));
        assert!(matches!(
            sign_session_challenge(&seed, fqdn, fp, &[0u8; 33]),
            Err(Error::Format(_))
        ));
    }
}
