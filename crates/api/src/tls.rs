//! Pure post-quantum TLS 1.3 [`rustls::crypto::CryptoProvider`] backed by `aws-lc-rs`.
//!
//! Zero elliptic-curve cryptography:
//! - Key exchange: ONLY NIST FIPS 203 `MLKEM1024` (preferred) and `MLKEM768`.
//! - Signatures: ONLY NIST FIPS 204 `ML_DSA_65` (preferred) and `ML_DSA_87`.
//! - Cipher suites: TLS 1.3 AEAD suites ONLY (`TLS13_AES_256_GCM_SHA384` preferred).
use std::{
    io,
    sync::{Arc, LazyLock},
};

use aws_lc_rs::{
    rand::{SecureRandom as _, SystemRandom},
    signature::{KeyPair as _, ML_DSA_65_SIGNING, PqdsaKeyPair},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use rustls::{
    SignatureScheme,
    crypto::{CryptoProvider, WebPkiSupportedAlgorithms, aws_lc_rs as rustls_aws_lc_rs},
};
use zeroize::Zeroizing;

static PQ_SIG_ALGS: LazyLock<WebPkiSupportedAlgorithms> = LazyLock::new(|| {
    let default = rustls_aws_lc_rs::default_provider().signature_verification_algorithms;
    let mapping: Vec<_> = default
        .mapping
        .iter()
        .copied()
        .filter(|(scheme, _)| {
            matches!(
                scheme,
                SignatureScheme::ML_DSA_65 | SignatureScheme::ML_DSA_87
            )
        })
        .collect();
    let all: Vec<_> = mapping
        .iter()
        .flat_map(|(_, algs)| algs.iter().copied())
        .collect();
    WebPkiSupportedAlgorithms {
        all: Box::leak(all.into_boxed_slice()),
        mapping: Box::leak(mapping.into_boxed_slice()),
    }
});

/// Returns a pure post-quantum TLS 1.3 [`CryptoProvider`] with zero ECC:
/// - `kx_groups`: `[MLKEM1024, MLKEM768]`
/// - `signature_verification_algorithms`: `[ML_DSA_65, ML_DSA_87]`
/// - `cipher_suites`: TLS 1.3 suites only (`TLS13_AES_256_GCM_SHA384` preferred)
pub fn pq_crypto_provider() -> Arc<CryptoProvider> {
    let mut provider = rustls_aws_lc_rs::default_provider();
    provider.cipher_suites = vec![
        rustls_aws_lc_rs::cipher_suite::TLS13_AES_256_GCM_SHA384,
        rustls_aws_lc_rs::cipher_suite::TLS13_AES_128_GCM_SHA256,
        rustls_aws_lc_rs::cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
    ];
    provider.kx_groups = vec![
        rustls_aws_lc_rs::kx_group::MLKEM1024,
        rustls_aws_lc_rs::kx_group::MLKEM768,
    ];
    provider.signature_verification_algorithms = *PQ_SIG_ALGS;
    Arc::new(provider)
}

/// Mints a self-signed X.509 v3 TLS 1.3 leaf certificate and PKCS#8 private key PEM using
/// NIST FIPS 204 `ML-DSA-65` (RFC 9881 OID `id-ml-dsa-65` = `2.16.840.1.101.3.4.3.18`,
/// zero ECC).
///
/// The leaf carries the single DNS SAN `dns_name` (typically [`crate::machine::SERVER_NAME`]),
/// `serverAuth` + `clientAuth` extended key usages, and `notAfter = 99991231235959Z` (clients
/// pin the leaf DER SHA-256 fingerprint).
pub fn mint_mldsa65_leaf(dns_name: &str) -> io::Result<(String, String)> {
    let key = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING)
        .map_err(|_| io::Error::other("could not generate ML-DSA-65 key"))?;
    leaf_of(&key, dns_name)
}

/// [`mint_mldsa65_leaf`] with the key that `seed` always gives.
pub fn mldsa65_leaf_from(seed: &[u8; 32], dns_name: &str) -> io::Result<(String, String)> {
    let key = PqdsaKeyPair::from_seed(&ML_DSA_65_SIGNING, seed).map_err(|_| io::Error::other("could not make the ML-DSA-65 key"))?;
    leaf_of(&key, dns_name)
}

fn leaf_of(key: &PqdsaKeyPair, dns_name: &str) -> io::Result<(String, String)> {
    let pkcs8 = Zeroizing::new(
        key.to_pkcs8v1()
            .map_err(|_| io::Error::other("could not encode ML-DSA-65 PKCS#8 key"))?
            .as_ref()
            .to_vec(),
    );

    let mut serial = [0u8; 16];
    SystemRandom::new()
        .fill(&mut serial)
        .map_err(|_| io::Error::other("OS randomness unavailable"))?;
    serial[0] &= 0x7F;
    if serial.iter().all(|&b| b == 0) {
        serial[15] = 1;
    }

    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .saturating_sub(300) as i64;
    let not_before = der_utc_or_generalized_time(now_secs);
    // RFC 5280 §4.1.2.5 sentinel for a certificate with no well-defined expiration date.
    let not_after = der_tlv(0x18, b"99991231235959Z");
    let validity = der_seq(&[&not_before, &not_after]);

    // RFC 9881 `id-ml-dsa-65` = 2.16.840.1.101.3.4.3.18; parameters MUST be absent.
    const OID_ML_DSA_65: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12];
    const OID_COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
    const OID_KEY_USAGE: &[u8] = &[0x55, 0x1D, 0x0F];
    const OID_SUBJECT_ALT_NAME: &[u8] = &[0x55, 0x1D, 0x11];
    const OID_BASIC_CONSTRAINTS: &[u8] = &[0x55, 0x1D, 0x13];
    const OID_EXT_KEY_USAGE: &[u8] = &[0x55, 0x1D, 0x25];
    const OID_EKU_SERVER_AUTH: &[u8] = &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01];
    const OID_EKU_CLIENT_AUTH: &[u8] = &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02];

    let alg_id = der_seq(&[&der_oid(OID_ML_DSA_65)]);
    let cn = der_seq(&[&der_oid(OID_COMMON_NAME), &der_tlv(0x0C, b"engine")]);
    let name = der_seq(&[&der_tlv(0x31, &cn)]);

    let spki_key = der_bit_string(0, key.public_key().as_ref());
    let spki = der_seq(&[&alg_id, &spki_key]);

    // Extensions: BasicConstraints (cA=FALSE), KeyUsage (digitalSignature), EKU (serverAuth, clientAuth), SAN (dNSName).
    let ext_bc = der_extension(OID_BASIC_CONSTRAINTS, true, &der_seq(&[]));
    let ext_ku = der_extension(OID_KEY_USAGE, true, &der_bit_string(7, &[0x80]));
    let ext_eku = der_extension(
        OID_EXT_KEY_USAGE,
        false,
        &der_seq(&[&der_oid(OID_EKU_SERVER_AUTH), &der_oid(OID_EKU_CLIENT_AUTH)]),
    );
    let ext_san = der_extension(
        OID_SUBJECT_ALT_NAME,
        false,
        &der_seq(&[&der_tlv(0x82, dns_name.as_bytes())]),
    );
    let extensions = der_tlv(0xA3, &der_seq(&[&ext_bc, &ext_ku, &ext_eku, &ext_san]));

    let version = der_tlv(0xA0, &der_int_unsigned(&[2]));
    let serial_der = der_int_unsigned(&serial);
    let tbs = der_seq(&[
        &version,
        &serial_der,
        &alg_id,
        &name,
        &validity,
        &name,
        &spki,
        &extensions,
    ]);

    let mut sig = vec![0u8; ML_DSA_65_SIGNING.signature_len()];
    let sig_len = key
        .sign(&tbs, &mut sig)
        .map_err(|_| io::Error::other("could not sign ML-DSA-65 machine leaf certificate"))?;
    let cert_der = der_seq(&[&tbs, &alg_id, &der_bit_string(0, &sig[..sig_len])]);

    Ok((
        encode_pem("CERTIFICATE", &cert_der),
        encode_pem("PRIVATE KEY", pkcs8.as_slice()),
    ))
}

fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
    let len = content.len();
    let mut out = Vec::with_capacity(2 + 4 + len);
    out.push(tag);
    if len < 128 {
        out.push(len as u8);
    } else {
        let be = len.to_be_bytes();
        let first = be.iter().position(|&b| b != 0).unwrap_or(be.len() - 1);
        let len_bytes = &be[first..];
        out.push(0x80 | len_bytes.len() as u8);
        out.extend_from_slice(len_bytes);
    }
    out.extend_from_slice(content);
    out
}

fn der_seq(parts: &[&[u8]]) -> Vec<u8> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut body = Vec::with_capacity(total);
    for part in parts {
        body.extend_from_slice(part);
    }
    der_tlv(0x30, &body)
}

fn der_oid(encoded: &[u8]) -> Vec<u8> {
    der_tlv(0x06, encoded)
}

fn der_int_unsigned(bytes: &[u8]) -> Vec<u8> {
    let first = bytes.iter().position(|&b| b != 0);
    let Some(first) = first else {
        return der_tlv(0x02, &[0]);
    };
    let trimmed = &bytes[first..];
    if trimmed[0] & 0x80 != 0 {
        let mut padded = Vec::with_capacity(trimmed.len() + 1);
        padded.push(0);
        padded.extend_from_slice(trimmed);
        der_tlv(0x02, &padded)
    } else {
        der_tlv(0x02, trimmed)
    }
}

fn der_bit_string(unused_bits: u8, data: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(1 + data.len());
    body.push(unused_bits);
    body.extend_from_slice(data);
    der_tlv(0x03, &body)
}

fn der_extension(oid: &[u8], critical: bool, value: &[u8]) -> Vec<u8> {
    let oid_der = der_oid(oid);
    let val_der = der_tlv(0x04, value);
    if critical {
        let crit_der = der_tlv(0x01, &[0xFF]);
        der_seq(&[&oid_der, &crit_der, &val_der])
    } else {
        der_seq(&[&oid_der, &val_der])
    }
}

fn utc_ymdhms(unix_secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400) as u32;
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32, hour, minute, second)
}

fn der_utc_or_generalized_time(unix_secs: i64) -> Vec<u8> {
    let (year, month, day, hour, minute, second) = utc_ymdhms(unix_secs);
    if (1950..=2049).contains(&year) {
        let s = format!(
            "{:02}{:02}{:02}{:02}{:02}{:02}Z",
            year % 100,
            month,
            day,
            hour,
            minute,
            second
        );
        der_tlv(0x17, s.as_bytes())
    } else {
        let s = format!("{year:04}{month:02}{day:02}{hour:02}{minute:02}{second:02}Z");
        der_tlv(0x18, s.as_bytes())
    }
}

fn encode_pem(label: &str, der: &[u8]) -> String {
    let b64 = STANDARD.encode(der);
    let mut out = String::with_capacity(b64.len() + label.len() * 2 + 64);
    out.push_str("-----BEGIN ");
    out.push_str(label);
    out.push_str("-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        out.push_str(std::str::from_utf8(chunk).expect("base64 is ASCII"));
        out.push('\n');
    }
    out.push_str("-----END ");
    out.push_str(label);
    out.push_str("-----\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::NamedGroup;

    #[test]
    fn pq_crypto_provider_is_pure_mlkem_and_mldsa_zero_ecc() {
        let provider = pq_crypto_provider();
        let groups: Vec<NamedGroup> = provider.kx_groups.iter().map(|g| g.name()).collect();
        assert_eq!(groups, vec![NamedGroup::MLKEM1024, NamedGroup::MLKEM768]);

        let schemes = provider
            .signature_verification_algorithms
            .supported_schemes();
        assert_eq!(
            schemes,
            vec![SignatureScheme::ML_DSA_65, SignatureScheme::ML_DSA_87]
        );
        assert_eq!(provider.signature_verification_algorithms.all.len(), 2);
        assert_eq!(provider.cipher_suites.len(), 3);
    }
}
