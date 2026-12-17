//! The machine lifetime: its boot id and TLS leaf, persisted with the root so a restarted
//! service is the same machine.
use platform::{
    lock::{Kind, LockFile},
    process::{Birth, State},
};
use super::grant::Layout;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
};
use platform::durable::Mode;

pub(crate) struct Lifetime {
    pub boot_id: String,
    pub cert_pem: String,
    pub key_pem: String,
    pub cert_der: Vec<u8>,
}

/// The root's lock as this machine's stable parent holds it. The service it forks lets its copy go (`let_go`): a service that
/// can't exit holds no root (cl-977).
static ROOT: std::sync::Mutex<Option<fs::File>> = std::sync::Mutex::new(None);

/// One machine per root. Every machine on a root holds this lock (`agent.lock`) for its life, and the launcher (`cozy
/// machine`) probes it before it starts or replaces one. A live holder refuses the root. A holder recorded stuck (`stuck`, it runs
/// no code again) is taken over at once; one still leaving is waited for on its handle at most `LEAVING`, then the root is
/// refused, naming it: no wait here is unbounded.
pub(crate) fn hold(layout: &Layout, stuck: &[super::stuck::Stuck]) -> io::Result<()> {
    fs::create_dir_all(&layout.state)?;
    let lock = LockFile::new(layout.state.join("agent.lock"));
    let held = match lock.try_lock(Kind::Exclusive)? {
        Some(held) => held,
        None => match waited(&lock, layout, stuck)? {
            Some(held) => held,
            None => return Ok(()),
        },
    };
    held.publish(&serde_json::to_vec(&Birth::own()?)?)?;
    // Held by this parent; never by an executor (close-on-exec), nor the service (`let_go`).
    *ROOT.lock().unwrap() = Some(held.keep());
    Ok(())
}

/// The forked service's copy of the root's lock, closed: only its stable parent holds the root.
#[cfg(unix)]
pub(crate) fn let_go() {
    drop(ROOT.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take());
}

/// The lock once its holder, no live machine, lets go; `None`: taken over unheld.
fn waited(lock: &LockFile, layout: &Layout, stuck: &[super::stuck::Stuck]) -> io::Result<Option<platform::lock::Held>> {
    let root = layout.root.display();
    let holder = lock.holder()?.and_then(|record| serde_json::from_slice::<Birth>(&record).ok());
    if let Some(stuck) = holder.as_ref().and_then(|birth| stuck.iter().find(|stuck| stuck.birth == *birth)) {
        tracing::warn!("this machine's root is held by the engine before this one ({}); this machine takes it over", stuck.line());
        return Ok(None);
    }
    // This parent before it exec'd an update (`supervise::exec`): whatever still holds it is of this machine.
    if holder.as_ref() == Some(&Birth::own()?) {
        tracing::warn!("this machine's root is still held from before its update; it serves on");
        return Ok(None);
    }
    let state = holder.as_ref().map(|birth| birth.state()).transpose().map_err(io::Error::other)?;
    if let (Some(live), Some(State::Live | State::Stopped)) = (&holder, state) {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("another machine owns the root {root} (pid {})", live.pid)));
    }
    // Wait while the leaving holder progresses on CPU/I/O (cl-1376, design/liveness.md §2);
    // refuse only once it is confirmed stuck/stalled on liveness evidence (never a magic 70 s clock).
    let mut stall_detail: Option<String> = None;
    if let (Some(birth), Some(exact)) = (
        holder.as_ref(),
        holder
            .as_ref()
            .and_then(|birth| platform::process::Exact::open(birth).ok().flatten()),
    ) {
        let mut watcher = platform::liveness::PidWatcher::new(birth.pid, std::time::Instant::now());
        while !exact
            .wait_for(platform::liveness::SAMPLE_INTERVAL)
            .unwrap_or(true)
        {
            if platform::contain::all_stuck(std::slice::from_ref(birth)) {
                stall_detail = Some("stuck_in_kernel".into());
                break;
            }
            let report = watcher.check(std::time::Instant::now(), 0);
            if report.is_stalled() {
                if report.evidence == Some(platform::liveness::Evidence::Exited) {
                    break;
                }
                stall_detail = Some(report.summary());
                break;
            }
        }
    }
    if let Some(held) = lock.try_lock(Kind::Exclusive)? {
        return Ok(Some(held));
    }
    let by = match &holder {
        Some(birth) => match platform::process::in_kernel(birth.pid) {
            Some(wchan) => format!(" by pid {}, in the kernel at {wchan}", birth.pid),
            None => format!(" by pid {}", birth.pid),
        },
        None => String::new(),
    };
    let why = stall_detail
        .map(|detail| format!(" ({detail})"))
        .unwrap_or_default();
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("the root {root} is still held{by}{why} after its machine ended: it can't exit, and a reboot frees it"),
    ))
}

/// Mints or reopens this root's lifetime.
pub(crate) fn open(layout: &Layout) -> io::Result<Lifetime> {
    for dir in [&layout.bootstrap, &layout.state] {
        fs::create_dir_all(dir)?;
    }
    let path = layout.state.join("boot-id");
    let boot_id = match fs::read_to_string(&path) {
        Ok(text) if !text.trim().is_empty() => text.trim().to_owned(),
        Ok(_) => return Err(invalid("the persisted boot id is empty")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let boot_id = URL_SAFE_NO_PAD.encode(random::<32>()?);
            write_atomic(&path, boot_id.as_bytes(), 0o400)?;
            boot_id
        }
        Err(e) => return Err(e),
    };
    if URL_SAFE_NO_PAD.decode(&boot_id).map(|b| b.len()) != Ok(32) {
        return Err(invalid(
            "the persisted boot id is not unpadded base64url for 32 bytes",
        ));
    }
    let (cert_path, key_path) = (
        layout.bootstrap.join("tls.crt"),
        layout.bootstrap.join("tls.key"),
    );
    if !cert_path.exists() {
        let (cert_pem, key_pem) = mint_leaf()?;
        write_atomic(&key_path, key_pem.as_bytes(), 0o400)?;
        write_atomic(&cert_path, cert_pem.as_bytes(), 0o444)?;
    }
    let cert_pem = fs::read_to_string(&cert_path)?;
    let key_pem = fs::read_to_string(&key_path)?;
    use rustls::pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer};
    let certs: Vec<_> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
        .collect::<Result<_, _>>()
        .map_err(io::Error::other)?;
    let [cert] = certs.as_slice() else {
        return Err(invalid("the machine leaf must be exactly one certificate"));
    };
    PrivateKeyDer::from_pem_slice(key_pem.as_bytes()).map_err(|_| invalid("the machine leaf has no private key"))?;
    Ok(Lifetime {
        boot_id,
        cert_der: cert.as_ref().to_vec(),
        cert_pem,
        key_pem,
    })
}

/// What signs this machine's worker requests to its Hub: the leaf's own key, which the Hub pinned
/// when it reached the machine at its provider's address. It is never sent anywhere.
pub(crate) fn worker_signer(key_pem: &str) -> io::Result<::api::hub::WorkerSigner> {
    use aws_lc_rs::{rand::SystemRandom, signature::{EcdsaKeyPair, ECDSA_P256_SHA256_ASN1_SIGNING}};
    use rustls::pki_types::{pem::PemObject, PrivatePkcs8KeyDer};
    let der = PrivatePkcs8KeyDer::from_pem_slice(key_pem.as_bytes())
        .map_err(|_| invalid("the machine leaf's key is not PKCS#8"))?;
    let key = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, der.secret_pkcs8_der())
        .map_err(|_| invalid("the machine leaf's key is not P-256"))?;
    let random = SystemRandom::new();
    Ok(std::sync::Arc::new(move |message: &[u8]| {
        (key.sign(&random, message).map(|signature| signature.as_ref().to_vec()))
            .map_err(|_| "the machine leaf could not sign".to_owned())
    }))
}

/// The leaf the Hub pins: P-256 (browsers' WebRTC DTLS takes no Ed25519), self-signed, exactly the
/// DNS SAN `cozy-worker`, usable as both TLS server and Tensorhub client, valid until year 9999
/// (clients pin the bytes). Minted once per machine root; its key is this machine's credential.
fn mint_leaf() -> io::Result<(String, String)> {
    use aws_lc_rs::{
        rand::SystemRandom,
        signature::{EcdsaKeyPair, KeyPair as _, ECDSA_P256_SHA256_ASN1_SIGNING},
    };
    let rng = SystemRandom::new();
    let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
        .map_err(|_| io::Error::other("could not generate P-256 key"))?;
    let key = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref())
        .map_err(|_| io::Error::other("could not load generated P-256 key"))?;

    let mut serial = random::<16>()?;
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

    // AlgorithmIdentifier for ecdsa-with-SHA256 (1.2.840.10045.4.3.2); RFC 5758 §3.2 omits parameters.
    const OID_ECDSA_WITH_SHA256: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02];
    const OID_EC_PUBLIC_KEY: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01];
    const OID_PRIME256V1: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07];
    const OID_COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
    const OID_KEY_USAGE: &[u8] = &[0x55, 0x1D, 0x0F];
    const OID_SUBJECT_ALT_NAME: &[u8] = &[0x55, 0x1D, 0x11];
    const OID_BASIC_CONSTRAINTS: &[u8] = &[0x55, 0x1D, 0x13];
    const OID_EXT_KEY_USAGE: &[u8] = &[0x55, 0x1D, 0x25];
    const OID_EKU_SERVER_AUTH: &[u8] = &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01];
    const OID_EKU_CLIENT_AUTH: &[u8] = &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02];

    let sig_alg = der_seq(&[&der_oid(OID_ECDSA_WITH_SHA256)]);
    let cn = der_seq(&[&der_oid(OID_COMMON_NAME), &der_tlv(0x0C, b"engine")]);
    let name = der_seq(&[&der_tlv(0x31, &cn)]);

    let spki_alg = der_seq(&[&der_oid(OID_EC_PUBLIC_KEY), &der_oid(OID_PRIME256V1)]);
    let spki_key = der_bit_string(0, key.public_key().as_ref());
    let spki = der_seq(&[&spki_alg, &spki_key]);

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
        &der_seq(&[&der_tlv(0x82, api::machine::SERVER_NAME.as_bytes())]),
    );
    let extensions = der_tlv(0xA3, &der_seq(&[&ext_bc, &ext_ku, &ext_eku, &ext_san]));

    let version = der_tlv(0xA0, &der_int_unsigned(&[2]));
    let serial_der = der_int_unsigned(&serial);
    let tbs = der_seq(&[&version, &serial_der, &sig_alg, &name, &validity, &name, &spki, &extensions]);

    let sig = key
        .sign(&rng, &tbs)
        .map_err(|_| io::Error::other("could not sign machine leaf certificate"))?;
    let cert_der = der_seq(&[&tbs, &sig_alg, &der_bit_string(0, sig.as_ref())]);

    Ok((
        encode_pem("CERTIFICATE", &cert_der),
        encode_pem("PRIVATE KEY", pkcs8.as_ref()),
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

/// Converts Unix timestamp seconds to `(year, month, day, hour, minute, second)` in UTC
/// using Howard Hinnant's civil-from-days formula.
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
        let s = format!("{:02}{:02}{:02}{:02}{:02}{:02}Z", year % 100, month, day, hour, minute, second);
        der_tlv(0x17, s.as_bytes())
    } else {
        let s = format!("{year:04}{month:02}{day:02}{hour:02}{minute:02}{second:02}Z");
        der_tlv(0x18, s.as_bytes())
    }
}

fn encode_pem(label: &str, der: &[u8]) -> String {
    let b64 = base64::engine::general_purpose::STANDARD.encode(der);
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

pub(crate) fn random<const N: usize>() -> io::Result<[u8; N]> {
    let mut out = [0; N];
    getrandom::fill(&mut out).map_err(|error| io::Error::other(error.to_string()))?;
    Ok(out)
}

pub(crate) fn write_atomic(target: &Path, data: &[u8], mode: u32) -> io::Result<()> {
    let dir = target
        .parent()
        .ok_or_else(|| invalid("a target needs a directory"))?;
    fs::create_dir_all(dir)?;
    let temp = dir.join(format!(".write-{}", URL_SAFE_NO_PAD.encode(random::<9>()?)));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)?;
        file.write_all(data)?;
        platform::durable::set_file_mode(&file, mode)?;
        file.sync_all()?;
        // Closed before it is named: an executable written here runs at once, and an open
        // writer (this one, or a fork's copy of it) makes exec fail with ETXTBSY.
        drop(file);
        fs::rename(&temp, target)?;
        Ok(platform::durable::sync_dir(dir)?)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn invalid(detail: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, detail.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read as _;
    use std::sync::Arc;

    #[test]
    fn utc_ymdhms_matches_known_dates() {
        assert_eq!(utc_ymdhms(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(utc_ymdhms(1_709_251_199), (2024, 2, 29, 23, 59, 59)); // leap day
        assert_eq!(utc_ymdhms(2_524_607_999), (2049, 12, 31, 23, 59, 59));
        assert_eq!(utc_ymdhms(2_524_608_000), (2050, 1, 1, 0, 0, 0));
        // RFC 5280 §4.1.2.5: <= 2049 uses UTCTime (0x17), >= 2050 uses GeneralizedTime (0x18).
        assert_eq!(der_utc_or_generalized_time(2_524_607_999)[0], 0x17);
        assert_eq!(der_utc_or_generalized_time(2_524_608_000)[0], 0x18);
    }

    #[test]
    fn der_primitives_encode_canonical_lengths_and_integers() {
        // Short-form (< 128) and long-form (>= 128, >= 256) definite lengths.
        assert_eq!(der_tlv(0x04, &[0xAA; 3]), vec![0x04, 0x03, 0xAA, 0xAA, 0xAA]);
        let len128 = der_tlv(0x04, &[0xBB; 128]);
        assert_eq!(&len128[..3], &[0x04, 0x81, 0x80]);
        assert_eq!(len128.len(), 3 + 128);
        let len260 = der_tlv(0x04, &[0xCC; 260]);
        assert_eq!(&len260[..4], &[0x04, 0x82, 0x01, 0x04]);
        assert_eq!(len260.len(), 4 + 260);

        // Positive DER INTEGER: minimal encoding, leading 0x00 only when MSB >= 0x80.
        assert_eq!(der_int_unsigned(&[0x00, 0x00]), vec![0x02, 0x01, 0x00]);
        assert_eq!(der_int_unsigned(&[0x00, 0x7F]), vec![0x02, 0x01, 0x7F]);
        assert_eq!(der_int_unsigned(&[0x80]), vec![0x02, 0x02, 0x00, 0x80]);
        assert_eq!(der_int_unsigned(&[0x00, 0x00, 0xFF, 0x01]), vec![0x02, 0x03, 0x00, 0xFF, 0x01]);
    }

    #[test]
    fn minted_leaf_completes_live_rustls_tls13_handshake_and_signs() {
        use aws_lc_rs::signature::{self, KeyPair as _};
        use rustls::{
            client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
            crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider},
            pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime},
            ClientConfig, ClientConnection, DigitallySignedStruct, ServerConfig, ServerConnection, SignatureScheme,
        };

        let (cert_pem, key_pem) = mint_leaf().expect("mint_leaf");
        let certs: Vec<_> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
            .collect::<Result<_, _>>()
            .expect("parse cert PEM");
        assert_eq!(certs.len(), 1);
        let cert_der = certs[0].clone();

        // Private key loads as PKCS#8 P-256 and `worker_signer` produces a verifiable signature.
        let pkcs8 = PrivatePkcs8KeyDer::from_pem_slice(key_pem.as_bytes()).expect("parse PKCS#8 PEM");
        let key_pair = signature::EcdsaKeyPair::from_pkcs8(
            &signature::ECDSA_P256_SHA256_ASN1_SIGNING,
            pkcs8.secret_pkcs8_der(),
        )
        .expect("P-256 key pair");
        let signer = worker_signer(&key_pem).expect("worker_signer");
        let msg = b"cozy-worker-identity-test";
        let sig = signer(msg).expect("sign message");
        let pub_key = signature::UnparsedPublicKey::new(
            &signature::ECDSA_P256_SHA256_ASN1,
            key_pair.public_key().as_ref(),
        );
        pub_key.verify(msg, &sig).expect("verify worker_signer signature");

        // Verify the certificate's own ECDSA-P256-SHA256 self-signature over TBSCertificate.
        let (tbs, cert_sig) = split_x509_tbs_and_sig(cert_der.as_ref());
        pub_key.verify(tbs, cert_sig).expect("verify X.509 self-signature");

        // Verify a full in-memory rustls TLS 1.3 handshake with signature verification succeeds.
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let server_key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes()).expect("server key");
        let server_cfg = Arc::new(
            ServerConfig::builder_with_provider(provider.clone())
                .with_protocol_versions(&[&rustls::version::TLS13])
                .expect("TLS 1.3")
                .with_no_client_auth()
                .with_single_cert(vec![cert_der.clone()], server_key)
                .expect("ServerConfig::with_single_cert"),
        );

        #[derive(Debug)]
        struct PinnedVerifier {
            expected: Vec<u8>,
            provider: Arc<CryptoProvider>,
        }
        impl ServerCertVerifier for PinnedVerifier {
            fn verify_server_cert(
                &self,
                end_entity: &CertificateDer<'_>,
                _: &[CertificateDer<'_>],
                _: &ServerName<'_>,
                _: &[u8],
                _: UnixTime,
            ) -> Result<ServerCertVerified, rustls::Error> {
                assert_eq!(end_entity.as_ref(), self.expected.as_slice());
                Ok(ServerCertVerified::assertion())
            }
            fn verify_tls12_signature(
                &self,
                message: &[u8],
                cert: &CertificateDer<'_>,
                dss: &DigitallySignedStruct,
            ) -> Result<HandshakeSignatureValid, rustls::Error> {
                verify_tls12_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
            }
            fn verify_tls13_signature(
                &self,
                message: &[u8],
                cert: &CertificateDer<'_>,
                dss: &DigitallySignedStruct,
            ) -> Result<HandshakeSignatureValid, rustls::Error> {
                verify_tls13_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
            }
            fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
                self.provider.signature_verification_algorithms.supported_schemes()
            }
        }

        let client_cfg = Arc::new(
            ClientConfig::builder_with_provider(provider.clone())
                .with_protocol_versions(&[&rustls::version::TLS13])
                .expect("TLS 1.3")
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(PinnedVerifier {
                    expected: cert_der.as_ref().to_vec(),
                    provider,
                }))
                .with_no_client_auth(),
        );
        let server_name = ServerName::try_from(api::machine::SERVER_NAME).expect("DNS name");
        let mut client = ClientConnection::new(client_cfg, server_name).expect("ClientConnection");
        let mut server = ServerConnection::new(server_cfg).expect("ServerConnection");

        // Drive the handshake to completion over in-memory buffers.
        let mut buf = Vec::new();
        for _ in 0..16 {
            if !client.is_handshaking() && !server.is_handshaking() {
                break;
            }
            buf.clear();
            let _ = client.write_tls(&mut buf);
            if !buf.is_empty() {
                server.read_tls(&mut buf.as_slice()).expect("server read_tls");
                server.process_new_packets().expect("server process");
            }
            buf.clear();
            let _ = server.write_tls(&mut buf);
            if !buf.is_empty() {
                client.read_tls(&mut buf.as_slice()).expect("client read_tls");
                client.process_new_packets().expect("client process");
            }
        }
        assert!(!client.is_handshaking() && !server.is_handshaking());

        // Exchange application bytes across the established TLS 1.3 session.
        client.writer().write_all(b"ping").expect("client write");
        buf.clear();
        client.write_tls(&mut buf).expect("client flush");
        server.read_tls(&mut buf.as_slice()).expect("server read");
        server.process_new_packets().expect("server process app");
        let mut received = [0u8; 4];
        server.reader().read_exact(&mut received).expect("server read app");
        assert_eq!(&received, b"ping");
    }

    /// Minimal DER reader for the test: extracts `(tbsCertificate, signatureValue_bytes)` from a
    /// top-level `Certificate ::= SEQUENCE { tbs, sigAlg, BIT STRING(sig) }`.
    fn split_x509_tbs_and_sig(der: &[u8]) -> (&[u8], &[u8]) {
        fn read_tlv(input: &[u8]) -> (u8, &[u8], &[u8], &[u8]) {
            let tag = input[0];
            let (len, hdr) = if input[1] < 0x80 {
                (input[1] as usize, 2)
            } else {
                let n = (input[1] & 0x7F) as usize;
                let mut len = 0usize;
                for &b in &input[2..2 + n] {
                    len = (len << 8) | b as usize;
                }
                (len, 2 + n)
            };
            let full = &input[..hdr + len];
            let body = &input[hdr..hdr + len];
            let rest = &input[hdr + len..];
            (tag, full, body, rest)
        }
        let (tag, _, seq_body, rest) = read_tlv(der);
        assert_eq!(tag, 0x30);
        assert!(rest.is_empty());
        let (tbs_tag, tbs_full, _, after_tbs) = read_tlv(seq_body);
        assert_eq!(tbs_tag, 0x30);
        let (alg_tag, _, _, after_alg) = read_tlv(after_tbs);
        assert_eq!(alg_tag, 0x30);
        let (sig_tag, _, sig_body, tail) = read_tlv(after_alg);
        assert_eq!(sig_tag, 0x03);
        assert!(tail.is_empty());
        assert_eq!(sig_body[0], 0); // 0 unused bits
        (tbs_full, &sig_body[1..])
    }
}
