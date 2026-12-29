//! Direct pure post-quantum TLS 1.3 (`MLKEM1024` + `ML_DSA_65`, zero ECC) host key-proof client.
//!
//! Before Calcifer ever seals a user's portable volume encryption key to a remote host, it
//! connects directly to the host's advertised `key_proof_endpoint` over PQ-TLS, extracts the
//! leaf certificate's `ML-DSA-65` SPKI, sends a fresh 32-byte CSPRNG challenge, verifies the
//! host's `ML-DSA-65` signature over `(host_id, kem_key_id, kem_public_key, challenge)`,
//! checks/pins `(host_id -> identity_fingerprint_sha256)` locally via [`HostPinStore`], and only
//! then seals the 512-bit volume key to the directly verified `ML-KEM-1024` public key.
use std::{
    sync::{Arc, OnceLock},
    time::Duration,
};

use api::{
    error::{Error, Kind},
    volume_key::{
        HostKeyProof, HostKeyProofRequest, HostKeyProofResponse, HostPinStore,
        VerifiedHostKeyProof, VolumeKey, extract_mldsa65_spki_public_key,
        generate_key_proof_challenge, verify_host_key_proof,
    },
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use platform::paths::Home;
use rustls::{
    DigitallySignedStruct, SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{CryptoProvider, verify_tls12_signature, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime},
};
use url::Url;

const KEY_PROOF_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_KEY_PROOF_RESPONSE_BYTES: usize = 64 * 1024;

/// Directly proves a target host's `ML-DSA-65` identity + `ML-KEM-1024` public key over pure
/// PQ-TLS, enforces local identity pinning ([`HostPinStore`]), verifies `scoped_volume_id`, and
/// seals `volume_key` to the verified `ML-KEM-1024` public key with AAD
/// `(scoped_volume_id, host_id, kem_key_id)`.
pub(crate) async fn prove_and_seal(
    home: &Home,
    advertised: &HostKeyProof,
    volume_key: &VolumeKey,
    scoped_volume_id: &str,
) -> Result<String, Error> {
    if let Some(hub_scoped) = advertised
        .scoped_volume_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && hub_scoped != scoped_volume_id
    {
        return Err(Error::new(
            Kind::Validation,
            "volume_scope_mismatch",
            format!(
                "Hub advertised scoped_volume_id '{hub_scoped}', which does not match this account's derived '{scoped_volume_id}'"
            ),
        ));
    }

    let verified = fetch_and_verify_key_proof(advertised).await?;
    HostPinStore::open(home).verify_or_pin(&verified.host_id, &verified.identity_fingerprint_sha256)?;

    volume_key.seal_for_host(
        &verified.kem_public_key,
        scoped_volume_id,
        &verified.host_id,
        &verified.kem_key_id,
    )
}

/// Connects directly to `advertised.key_proof_endpoint` over pure PQ-TLS (`MLKEM1024` +
/// `ML_DSA_65`), sends a fresh 32-byte CSPRNG challenge, verifies the TLS leaf `ML-DSA-65` SPKI
/// and the `ML-DSA-65` challenge signature, and returns the verified `ML-KEM-1024` public key and
/// identity fingerprint.
pub(crate) async fn fetch_and_verify_key_proof(
    advertised: &HostKeyProof,
) -> Result<VerifiedHostKeyProof, Error> {
    let endpoint = validate_endpoint(&advertised.key_proof_endpoint)?;
    let challenge = generate_key_proof_challenge()?;

    let leaf_mldsa65_pk = Arc::new(OnceLock::<Vec<u8>>::new());
    let verifier = Arc::new(KeyProofVerifier {
        provider: api::tls::pq_crypto_provider(),
        leaf_mldsa65_pk: leaf_mldsa65_pk.clone(),
    });
    let mut tls = rustls::ClientConfig::builder_with_provider(verifier.provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| {
            Error::new(
                Kind::Internal,
                "host_key_proof_tls",
                format!("PQ-TLS configuration error: {e}"),
            )
        })?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];

    let client = tensorfs::fetch::http(&[])
        .map_err(|e| {
            Error::new(
                Kind::Internal,
                "host_key_proof_tls",
                format!("HTTP client initialization failed: {}", e.detail),
            )
        })?
        .redirect(reqwest::redirect::Policy::none())
        .tls_backend_preconfigured(tls)
        .timeout(KEY_PROOF_TIMEOUT)
        .no_proxy()
        .build()
        .map_err(|e| {
            Error::new(
                Kind::Internal,
                "host_key_proof_tls",
                format!("PQ-TLS client build failed: {e}"),
            )
        })?;

    let req_body = HostKeyProofRequest {
        challenge_b64: STANDARD.encode(challenge),
    };
    let mut resp = client
        .post(endpoint.clone())
        .header(reqwest::header::ACCEPT, "application/json")
        .json(&req_body)
        .send()
        .await
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "host_key_proof_unreachable",
                format!(
                    "could not verify target host '{}' directly at {}: {e}",
                    advertised.host_id, endpoint
                ),
            )
        })?;

    let status = resp.status();
    let mut body = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "host_key_proof_unreachable",
            format!(
                "interrupted reading host key proof from {}: {e}",
                endpoint
            ),
        )
    })? {
        if body.len().saturating_add(chunk.len()) > MAX_KEY_PROOF_RESPONSE_BYTES {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                "host key-proof response exceeded maximum size",
            ));
        }
        body.extend_from_slice(&chunk);
    }
    if !status.is_success() {
        return Err(Error::new(
            Kind::Unavailable,
            "host_key_proof_failed",
            format!(
                "host '{}' key-proof endpoint {} answered HTTP {}",
                advertised.host_id,
                endpoint,
                status.as_u16()
            ),
        ));
    }

    let proof: HostKeyProofResponse = serde_json::from_slice(&body).map_err(|e| {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            format!("host key-proof endpoint returned malformed JSON: {e}"),
        )
    })?;

    let leaf_pk = leaf_mldsa65_pk.get().ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            "PQ-TLS handshake completed without capturing ML-DSA-65 leaf SPKI",
        )
    })?;

    verify_host_key_proof(&proof, advertised, &challenge, leaf_pk)
}

fn validate_endpoint(raw: &str) -> Result<Url, Error> {
    let trimmed = raw.trim();
    let url = Url::parse(trimmed).map_err(|_| {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            format!("invalid host key_proof_endpoint {trimmed:?}"),
        )
    })?;
    if url.scheme() != "https"
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            format!(
                "host key_proof_endpoint {trimmed:?} must be a clean https:// URL without credentials, query, or fragment"
            ),
        ));
    }
    Ok(url)
}

#[derive(Debug)]
struct KeyProofVerifier {
    provider: Arc<CryptoProvider>,
    leaf_mldsa65_pk: Arc<OnceLock<Vec<u8>>>,
}

impl ServerCertVerifier for KeyProofVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let pk = extract_mldsa65_spki_public_key(end_entity.as_ref()).map_err(|e| {
            rustls::Error::General(format!(
                "host key-proof TLS leaf does not carry a valid ML-DSA-65 SPKI: {}",
                e.message
            ))
        })?;
        let _ = self.leaf_mldsa65_pk.set(pk);
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use api::{
        machine::capability::MlDsa65Keypair,
        volume_key::{
            HostSealingKeypair, KEY_PROOF_CHALLENGE_BYTES, VOLUME_KEY_BYTES,
            build_key_proof_message, identity_fingerprint_sha256,
        },
    };
    use axum::{Json, Router, routing::post};
    use hyper::body::Incoming;
    use hyper_util::{
        rt::{TokioExecutor, TokioIo},
        server::conn::auto,
        service::TowerToHyperService,
    };
    use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer, pem::PemObject as _};
    use tokio_rustls::TlsAcceptor;

    /// Pure PQ-TLS (`MLKEM1024` + `ML_DSA_65`) mock host serving `POST /v1/host/key-proof` for
    /// tests, using the exact same wire format and `ML-KEM-1024` decapsulation as a real host.
    pub(crate) struct MockPqKeyProofHost {
        pub(crate) host_id: String,
        pub(crate) endpoint: String,
        pub(crate) kem_key_id: String,
        pub(crate) identity_fp: String,
        kem: Arc<HostSealingKeypair>,
        task: tokio::task::AbortHandle,
    }

    impl Drop for MockPqKeyProofHost {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl MockPqKeyProofHost {
        pub(crate) async fn spawn(host_id: &str) -> Self {
            Self::spawn_with_behavior(host_id, MockBehavior::Normal).await
        }

        pub(crate) async fn spawn_with_behavior(host_id: &str, behavior: MockBehavior) -> Self {
            let (cert_pem, key_pem) = api::tls::mint_mldsa65_leaf("127.0.0.1").unwrap();
            let cert_der = CertificateDer::from_pem_slice(cert_pem.as_bytes()).unwrap();
            let key_pkcs8 = PrivatePkcs8KeyDer::from_pem_slice(key_pem.as_bytes()).unwrap();
            let identity_kp =
                Arc::new(MlDsa65Keypair::from_pkcs8(key_pkcs8.secret_pkcs8_der()).unwrap());
            let identity_pk = identity_kp.public_key().to_vec();
            let identity_fp = identity_fingerprint_sha256(&identity_pk);

            let kem = Arc::new(HostSealingKeypair::generate().unwrap());
            let kem_key_id = kem.kem_key_id().to_owned();
            let kem_pk = kem.kem_public_key().to_vec();

            let mut server_cfg =
                rustls::ServerConfig::builder_with_provider(api::tls::pq_crypto_provider())
                    .with_protocol_versions(&[&rustls::version::TLS13])
                    .unwrap()
                    .with_no_client_auth()
                    .with_single_cert(vec![cert_der], PrivateKeyDer::Pkcs8(key_pkcs8))
                    .unwrap();
            server_cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
            let acceptor = TlsAcceptor::from(Arc::new(server_cfg));

            let host_id_s = host_id.to_owned();
            let kem_key_id_s = kem_key_id.clone();
            let kem_pk_c = kem_pk.clone();
            let app = Router::new().route(
                "/v1/host/key-proof",
                post(move |Json(req): Json<HostKeyProofRequest>| {
                    let host_id_s = host_id_s.clone();
                    let kem_key_id_s = kem_key_id_s.clone();
                    let kem_pk_c = kem_pk_c.clone();
                    let identity_kp = identity_kp.clone();
                    let identity_pk = identity_pk.clone();
                    async move {
                        let raw_challenge = STANDARD.decode(req.challenge_b64.trim()).unwrap();
                        let mut challenge = [0u8; KEY_PROOF_CHALLENGE_BYTES];
                        challenge.copy_from_slice(&raw_challenge);
                        if matches!(behavior, MockBehavior::ReplayStaleChallenge) {
                            challenge[0] ^= 0xFF;
                        }
                        let (signing_kp, reported_pk) = match behavior {
                            MockBehavior::MismatchIdentitySpki => {
                                let other = MlDsa65Keypair::generate().unwrap();
                                let pk = other.public_key().to_vec();
                                (Arc::new(other), pk)
                            }
                            _ => (identity_kp, identity_pk),
                        };
                        let msg =
                            build_key_proof_message(&host_id_s, &kem_key_id_s, &kem_pk_c, &challenge);
                        let sig = signing_kp.sign(&msg).unwrap();
                        Json(HostKeyProofResponse {
                            host_id: host_id_s,
                            kem_key_id: kem_key_id_s,
                            kem_public_key_b64: STANDARD.encode(&kem_pk_c),
                            identity_public_key_b64: STANDARD.encode(&reported_pk),
                            challenge_b64: STANDARD.encode(challenge),
                            signature_b64: STANDARD.encode(sig),
                        })
                    }
                }),
            );

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let task = tokio::spawn(async move {
                loop {
                    let Ok((tcp, _)) = listener.accept().await else {
                        break;
                    };
                    let acceptor = acceptor.clone();
                    let app = app.clone();
                    tokio::spawn(async move {
                        let Ok(tls) = acceptor.accept(tcp).await else {
                            return;
                        };
                        let svc = TowerToHyperService::new(app);
                        let _ = auto::Builder::new(TokioExecutor::new())
                            .serve_connection(
                                TokioIo::new(tls),
                                hyper::service::service_fn(move |req: hyper::Request<Incoming>| {
                                    hyper::service::Service::call(&svc, req)
                                }),
                            )
                            .await;
                    });
                }
            })
            .abort_handle();

            Self {
                host_id: host_id.to_owned(),
                endpoint: format!("https://{addr}/v1/host/key-proof"),
                kem_key_id,
                identity_fp,
                kem,
                task,
            }
        }

        pub(crate) fn advertised(&self, scoped_volume_id: Option<String>) -> HostKeyProof {
            HostKeyProof {
                host_id: self.host_id.clone(),
                key_proof_endpoint: self.endpoint.clone(),
                kem_key_id: self.kem_key_id.clone(),
                identity_fingerprint_sha256: Some(self.identity_fp.clone()),
                scoped_volume_id,
            }
        }

        pub(crate) fn unseal(
            &self,
            sealed_b64: &str,
            scoped_volume_id: &str,
        ) -> Result<[u8; VOLUME_KEY_BYTES], String> {
            self.kem
                .unseal_volume_key(sealed_b64, scoped_volume_id, &self.host_id)
                .map(|z| *z)
                .map_err(|e| e.message.clone())
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) enum MockBehavior {
        Normal,
        MismatchIdentitySpki,
        ReplayStaleChallenge,
    }

    #[tokio::test]
    async fn direct_pq_tls_host_proof_pins_identity_seals_and_blocks_mitm_swap() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let hub = api::config::Origin::parse("https://hub.example.test").unwrap();

        let vol_key = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("us-east"),
            true,
        )
        .unwrap();
        let scoped = vol_key.scoped_volume_id().unwrap();

        // 1. Direct PQ-TLS verification + TOFU pin + ML-KEM-1024 seal/unseal roundtrip.
        let host = MockPqKeyProofHost::spawn("host-01").await;
        let sealed = prove_and_seal(&home, &host.advertised(Some(scoped.clone())), &vol_key, &scoped)
            .await
            .expect("PQ-TLS proof & seal succeeds");
        let recovered = host.unseal(&sealed, &scoped).expect("host unseals volume key");
        assert_eq!(&recovered, vol_key.key_bytes());
        assert_eq!(
            HostPinStore::open(&home).pinned("host-01").unwrap().as_deref(),
            Some(host.identity_fp.as_str())
        );

        // 2. MITM identity-key substitution on subsequent wake for the same host_id MUST FAIL!
        let mitm_host = MockPqKeyProofHost::spawn("host-01").await;
        let mitm_err = prove_and_seal(
            &home,
            &mitm_host.advertised(Some(scoped.clone())),
            &vol_key,
            &scoped,
        )
        .await
        .unwrap_err();
        assert_eq!(mitm_err.code, "host_identity_key_changed");

        // 3. Mismatched TLS leaf SPKI vs JSON identity key MUST FAIL!
        let bad_spki =
            MockPqKeyProofHost::spawn_with_behavior("host-spki", MockBehavior::MismatchIdentitySpki)
                .await;
        let mut adv = bad_spki.advertised(Some(scoped.clone()));
        adv.identity_fingerprint_sha256 = None;
        assert_eq!(
            prove_and_seal(&home, &adv, &vol_key, &scoped)
                .await
                .unwrap_err()
                .code,
            "host_key_proof_invalid"
        );

        // 4. Stale / replayed challenge MUST FAIL!
        let bad_chal = MockPqKeyProofHost::spawn_with_behavior(
            "host-chal",
            MockBehavior::ReplayStaleChallenge,
        )
        .await;
        assert_eq!(
            prove_and_seal(&home, &bad_chal.advertised(Some(scoped.clone())), &vol_key, &scoped)
                .await
                .unwrap_err()
                .code,
            "host_key_proof_invalid"
        );
    }
}
