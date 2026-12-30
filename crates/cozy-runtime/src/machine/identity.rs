//! The machine lifetime: its boot id and TLS leaf, persisted with the root so a restarted
//! service is the same machine.
use platform::{
    lock::LockFile,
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
    let held = match lock.claim()? {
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
    if let Some(held) = lock.claim()? {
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
    open_as(layout, None)
}

/// `open`, as the machine that `own` says where it's told.
pub(crate) fn open_as(layout: &Layout, own: Option<&super::own::Own>) -> io::Result<Lifetime> {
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
    let (cert_pem, key_pem) = match own {
        Some(own) => own.leaf(&layout.bootstrap)?,
        None => leaf_in(&layout.bootstrap)?,
    };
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

/// The certificate kept in `dir`, made there if there's none, and its key.
fn leaf_in(dir: &Path) -> io::Result<(String, String)> {
    let (cert_path, key_path) = (dir.join("tls.crt"), dir.join("tls.key"));
    match fs::read_to_string(&cert_path) {
        Ok(cert_pem) => return Ok((cert_pem, fs::read_to_string(&key_path)?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    // A key without its certificate may be the one that others know this machine by: put aside, never written over.
    if key_path.try_exists()? {
        fs::rename(&key_path, dir.join(format!("tls.key.{}", URL_SAFE_NO_PAD.encode(random::<9>()?))))?;
    }
    let (cert_pem, key_pem) = mint_leaf()?;
    write_atomic(&key_path, key_pem.as_bytes(), 0o400)?;
    write_atomic(&cert_path, cert_pem.as_bytes(), 0o444)?;
    Ok((cert_pem, key_pem))
}

/// What signs this machine's worker requests to its Hub: the leaf's own FIPS 204 `ML-DSA-65`
/// key, which the Hub pinned when it reached the machine at its provider's address. It is never
/// sent anywhere.
pub(crate) fn worker_signer(key_pem: &str) -> io::Result<::api::hub::WorkerSigner> {
    use aws_lc_rs::signature::{PqdsaKeyPair, ML_DSA_65_SIGNING};
    use rustls::pki_types::{pem::PemObject, PrivatePkcs8KeyDer};
    let der = PrivatePkcs8KeyDer::from_pem_slice(key_pem.as_bytes())
        .map_err(|_| invalid("the machine leaf's key is not PKCS#8"))?;
    let key = PqdsaKeyPair::from_pkcs8(&ML_DSA_65_SIGNING, der.secret_pkcs8_der())
        .map_err(|_| invalid("the machine leaf's key is not ML-DSA-65"))?;
    Ok(std::sync::Arc::new(move |message: &[u8]| {
        let mut sig = vec![0u8; ML_DSA_65_SIGNING.signature_len()];
        key.sign(message, &mut sig)
            .map(|len| {
                sig.truncate(len);
                sig
            })
            .map_err(|_| "the machine leaf could not sign".to_owned())
    }))
}

/// The leaf the Hub pins: pure FIPS 204 `ML-DSA-65` (RFC 9881 OID `id-ml-dsa-65`), self-signed,
/// carrying DNS SAN `cozy-worker`, usable as both TLS server and TensorHub client, valid until
/// year 9999 (clients pin the leaf DER SHA-256). Minted once per machine root.
fn mint_leaf() -> io::Result<(String, String)> {
    ::api::tls::mint_mldsa65_leaf(::api::machine::SERVER_NAME)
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

    /// A certificate that can't be read is no reason for another key, and where there's none any more, the key that's left is put aside.
    #[cfg(unix)]
    #[test]
    fn a_machines_key_is_never_written_over() {
        let dir = tempfile::tempdir().unwrap();
        let (cert, key) = (dir.path().join("tls.crt"), dir.path().join("tls.key"));
        let made = leaf_in(dir.path()).unwrap();
        fs::rename(&cert, dir.path().join("kept")).unwrap();
        std::os::unix::fs::symlink(&cert, &cert).unwrap();
        assert!(leaf_in(dir.path()).is_err());
        assert_eq!(fs::read_to_string(&key).unwrap(), made.1);
        fs::rename(dir.path().join("kept"), &cert).unwrap();
        assert_eq!(leaf_in(dir.path()).unwrap(), made);

        fs::remove_file(&cert).unwrap();
        let next = leaf_in(dir.path()).unwrap();
        assert!(next != made && next == leaf_in(dir.path()).unwrap());
        assert!(fs::read_dir(dir.path()).unwrap().any(|file| fs::read_to_string(file.unwrap().path()).unwrap() == made.1));
    }

    #[test]
    fn minted_leaf_completes_live_rustls_tls13_handshake_and_signs() {
        use aws_lc_rs::signature::{self, KeyPair as _};
        use rustls::{
            client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
            crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider},
            pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime},
            ClientConfig, ClientConnection, DigitallySignedStruct, NamedGroup, ServerConfig, ServerConnection, SignatureScheme,
        };

        let (cert_pem, key_pem) = mint_leaf().expect("mint_leaf");
        let certs: Vec<_> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
            .collect::<Result<_, _>>()
            .expect("parse cert PEM");
        assert_eq!(certs.len(), 1);
        let cert_der = certs[0].clone();

        // Private key loads as PKCS#8 ML-DSA-65 and `worker_signer` produces a 3309-byte verifiable signature.
        let pkcs8 = PrivatePkcs8KeyDer::from_pem_slice(key_pem.as_bytes()).expect("parse PKCS#8 PEM");
        let key_pair = signature::PqdsaKeyPair::from_pkcs8(
            &signature::ML_DSA_65_SIGNING,
            pkcs8.secret_pkcs8_der(),
        )
        .expect("ML-DSA-65 key pair");
        let signer = worker_signer(&key_pem).expect("worker_signer");
        let msg = b"cozy-worker-identity-test";
        let sig = signer(msg).expect("sign message");
        assert_eq!(sig.len(), api::machine::capability::ML_DSA_65_SIGNATURE_BYTES);
        let pub_key = signature::UnparsedPublicKey::new(
            &signature::ML_DSA_65,
            key_pair.public_key().as_ref(),
        );
        pub_key.verify(msg, &sig).expect("verify worker_signer ML-DSA-65 signature");

        // Verify the certificate's own ML-DSA-65 self-signature over TBSCertificate.
        let (tbs, cert_sig) = split_x509_tbs_and_sig(cert_der.as_ref());
        pub_key.verify(tbs, cert_sig).expect("verify X.509 ML-DSA-65 self-signature");

        // Verify a full in-memory rustls TLS 1.3 handshake using the PURE PQ provider
        // (`[MLKEM1024, MLKEM768]` + `[ML_DSA_65, ML_DSA_87]`, ZERO ECC!).
        let provider = api::tls::pq_crypto_provider();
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
                assert_eq!(dss.scheme, SignatureScheme::ML_DSA_65);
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

        // Drive the handshake to completion over in-memory buffers (draining all fragmented
        // TLS 1.3 records for the ML-DSA-65 cert + ML-KEM-1024 key share).
        let mut buf = Vec::new();
        for _ in 0..32 {
            if !client.is_handshaking() && !server.is_handshaking() {
                break;
            }
            buf.clear();
            while client.wants_write() {
                client.write_tls(&mut buf).expect("client write_tls");
            }
            if !buf.is_empty() {
                let mut slice = buf.as_slice();
                while !slice.is_empty() {
                    server.read_tls(&mut slice).expect("server read_tls");
                    server.process_new_packets().expect("server process");
                }
            }
            buf.clear();
            while server.wants_write() {
                server.write_tls(&mut buf).expect("server write_tls");
            }
            if !buf.is_empty() {
                let mut slice = buf.as_slice();
                while !slice.is_empty() {
                    client.read_tls(&mut slice).expect("client read_tls");
                    client.process_new_packets().expect("client process");
                }
            }
        }
        assert!(!client.is_handshaking() && !server.is_handshaking());
        assert_eq!(
            client.negotiated_key_exchange_group().map(|g| g.name()),
            Some(NamedGroup::MLKEM1024)
        );
        assert_eq!(
            server.negotiated_key_exchange_group().map(|g| g.name()),
            Some(NamedGroup::MLKEM1024)
        );

        // Exchange application bytes across the established PQ TLS 1.3 session.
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
