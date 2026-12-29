//! Direct pure post-quantum TLS 1.3 (`MLKEM1024` + `ML_DSA_65`, zero ECC) host key-proof client.
//!
//! Before Calcifer ever seals a user's portable volume encryption key to a remote host, it:
//! 1. Validates `key_proof_endpoint` (`https://`, exact path `/v1/host/key-proof`, no credentials,
//!    query, or fragment, and strictly public unicast IP literals & DNS-resolved addresses to
//!    prevent SSRF),
//! 2. Connects directly to the validated socket address over pure PQ-TLS (`MLKEM1024` + `ML_DSA_65`),
//!    extracts the leaf certificate's raw `ML-DSA-65` SPKI and DER bytes,
//! 3. Sends a fresh 32-byte CSPRNG challenge over HTTP/1.1 with zero redirects and a 64 KiB cap,
//! 4. Verifies the host's `ML-DSA-65` signature over length-prefixed
//!    `(host_id, kem_key_id, kem_public_key, challenge, seal_nonce)`,
//! 5. Authorizes `(hub_origin, host_id) -> identity_fingerprint_sha256` via [`HostPinStore`]
//!    (hub-scoped pins, rental-to-host binding, optional pure-PQ Fleet Root CA, optional allowlist,
//!    and fail-closed `host_identity_unpinned` for unpinned hosts on existing volume keys),
//! 6. Seals the 512-bit volume key to the directly verified `ML-KEM-1024` public key with AAD
//!    binding `(scoped_volume_id, host_id, kem_key_id, seal_nonce, creator_public_key)`.
use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{Arc, OnceLock},
    time::Duration,
};

use api::{
    config::Origin,
    error::{Error, Kind},
    volume_key::{
        HostKeyProof, HostKeyProofRequest, HostKeyProofResponse, HostPinStore,
        VerifiedHostKeyProof, VolumeKey, extract_mldsa65_spki_public_key,
        generate_key_proof_challenge, verify_host_key_proof,
    },
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use hyper::{Method, Request, header};
use hyper_util::rt::TokioIo;
use platform::paths::Home;
use rustls::{
    DigitallySignedStruct, SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{CryptoProvider, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime},
};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use url::{Host, Url};

const KEY_PROOF_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_KEY_PROOF_RESPONSE_BYTES: usize = 64 * 1024;
const KEY_PROOF_PATH: &str = "/v1/host/key-proof";

/// Directly proves a target host's `ML-DSA-65` identity + `ML-KEM-1024` public key over pure
/// PQ-TLS, enforces hub-scoped identity pinning / optional Fleet Root CA / rental host binding
/// ([`HostPinStore`]), verifies `scoped_volume_id`, and seals `volume_key` to the verified
/// `ML-KEM-1024` public key with AAD
/// `(scoped_volume_id, host_id, kem_key_id, seal_nonce, creator_public_key)`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prove_and_seal(
    home: &Home,
    hub: &Origin,
    advertised: &HostKeyProof,
    volume_key: &VolumeKey,
    scoped_volume_id: &str,
    creator_public_key: &str,
    existing_volume_key: bool,
    expected_rental_host_id: Option<&str>,
    trusted_host_fingerprints: &BTreeMap<String, String>,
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
    HostPinStore::open(home).authorize_host(
        hub.as_str(),
        &verified.host_id,
        &advertised.key_proof_endpoint,
        &verified.identity_fingerprint_sha256,
        Some(&verified.leaf_cert_der),
        existing_volume_key,
        expected_rental_host_id,
        trusted_host_fingerprints,
    )?;

    volume_key.seal_for_host(
        &verified.kem_public_key,
        scoped_volume_id,
        &verified.host_id,
        &verified.kem_key_id,
        &verified.seal_nonce,
        creator_public_key,
    )
}

/// Connects directly to `advertised.key_proof_endpoint` over pure PQ-TLS (`MLKEM1024` +
/// `ML_DSA_65`), sends a fresh 32-byte CSPRNG challenge, verifies the TLS leaf `ML-DSA-65` SPKI
/// and the `ML-DSA-65` challenge+nonce signature, and returns the verified `ML-KEM-1024` public
/// key, single-use `seal_nonce`, leaf certificate DER, and identity fingerprint.
pub(crate) async fn fetch_and_verify_key_proof(
    advertised: &HostKeyProof,
) -> Result<VerifiedHostKeyProof, Error> {
    let endpoint = validate_endpoint(&advertised.key_proof_endpoint)?;
    let challenge = generate_key_proof_challenge()?;

    let host_str = endpoint.host_str().ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            "host key_proof_endpoint is missing a host",
        )
    })?;
    let port = endpoint.port_or_known_default().unwrap_or(443);
    let host_header = match endpoint.port() {
        Some(p) => format!("{host_str}:{p}"),
        None => host_str.to_owned(),
    };
    let sni_host = host_str.trim_matches(['[', ']']);
    let server_name = ServerName::try_from(sni_host.to_owned()).map_err(|_| {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            format!("invalid TLS server name in key_proof_endpoint {host_str:?}"),
        )
    })?;

    let leaf_mldsa65_pk = Arc::new(OnceLock::<Vec<u8>>::new());
    let leaf_cert_der = Arc::new(OnceLock::<Vec<u8>>::new());
    let verifier = Arc::new(KeyProofVerifier {
        provider: api::tls::pq_crypto_provider(),
        leaf_mldsa65_pk: leaf_mldsa65_pk.clone(),
        leaf_cert_der: leaf_cert_der.clone(),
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
    tls.alpn_protocols = vec![b"http/1.1".to_vec()];
    let connector = TlsConnector::from(Arc::new(tls));

    let req_bytes = serde_json::to_vec(&HostKeyProofRequest {
        challenge_b64: STANDARD.encode(challenge),
    })
    .map_err(|e| {
        Error::new(
            Kind::Internal,
            "host_key_proof_invalid",
            format!("failed to encode host key-proof request: {e}"),
        )
    })?;

    let (status, body) = tokio::time::timeout(
        KEY_PROOF_TIMEOUT,
        execute_key_proof_http1(
            &advertised.host_id,
            &endpoint,
            sni_host,
            port,
            &host_header,
            server_name,
            connector,
            req_bytes,
        ),
    )
    .await
    .map_err(|_| {
        Error::new(
            Kind::Unavailable,
            "host_key_proof_unreachable",
            format!(
                "timed out verifying target host '{}' directly at {}",
                advertised.host_id, endpoint
            ),
        )
    })??;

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
    let leaf_der = leaf_cert_der.get().cloned().ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            "PQ-TLS handshake completed without capturing leaf certificate DER",
        )
    })?;

    let mut verified = verify_host_key_proof(&proof, advertised, &challenge, leaf_pk)?;
    verified.leaf_cert_der = leaf_der;
    Ok(verified)
}

#[allow(clippy::too_many_arguments)]
async fn execute_key_proof_http1(
    host_id: &str,
    endpoint: &Url,
    resolve_host: &str,
    port: u16,
    host_header: &str,
    server_name: ServerName<'static>,
    connector: TlsConnector,
    req_bytes: Vec<u8>,
) -> Result<(hyper::StatusCode, Vec<u8>), Error> {
    let addrs = resolve_and_validate_addrs(resolve_host, port, endpoint).await?;
    let mut last_err = None;
    let mut tcp = None;
    for addr in addrs {
        // Re-check right before connect to guard against any unexpected socket address.
        if !is_allowed_key_proof_ip(addr.ip()) {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                format!(
                    "host key_proof_endpoint {} resolved to disallowed non-public IP {}",
                    endpoint,
                    addr.ip()
                ),
            ));
        }
        match TcpStream::connect(addr).await {
            Ok(stream) => {
                tcp = Some(stream);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let tcp = tcp.ok_or_else(|| {
        Error::new(
            Kind::Unavailable,
            "host_key_proof_unreachable",
            format!(
                "could not connect to target host '{}' directly at {}: {}",
                host_id,
                endpoint,
                last_err.map_or_else(|| "no reachable address".into(), |e| e.to_string())
            ),
        )
    })?;

    let tls_stream = connector.connect(server_name, tcp).await.map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "host_key_proof_unreachable",
            format!(
                "PQ-TLS handshake failed verifying target host '{}' at {}: {e}",
                host_id, endpoint
            ),
        )
    })?;

    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(tls_stream))
        .await
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "host_key_proof_unreachable",
                format!("HTTP/1.1 handshake failed at {}: {e}", endpoint),
            )
        })?;
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(Method::POST)
        .uri(KEY_PROOF_PATH)
        .header(header::HOST, host_header)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, "application/json")
        .header(header::CONNECTION, "close")
        .body(axum::body::Body::from(req_bytes))
        .map_err(|e| {
            Error::new(
                Kind::Internal,
                "host_key_proof_invalid",
                format!("failed to build HTTP request: {e}"),
            )
        })?;

    let resp = sender.send_request(req).await.map_err(|e| {
        conn_task.abort();
        Error::new(
            Kind::Unavailable,
            "host_key_proof_unreachable",
            format!(
                "could not verify target host '{}' directly at {}: {e}",
                host_id, endpoint
            ),
        )
    })?;

    let status = resp.status();
    let body = axum::body::to_bytes(
        axum::body::Body::new(resp.into_body()),
        MAX_KEY_PROOF_RESPONSE_BYTES,
    )
    .await
    .map_err(|e| {
        conn_task.abort();
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            format!("host key-proof response invalid or exceeded maximum size: {e}"),
        )
    })?;
    conn_task.abort();
    Ok((status, body.to_vec()))
}

async fn resolve_and_validate_addrs(
    host: &str,
    port: u16,
    endpoint: &Url,
) -> Result<Vec<SocketAddr>, Error> {
    let resolved: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "host_key_proof_unreachable",
                format!("could not resolve host key_proof_endpoint {endpoint}: {e}"),
            )
        })?
        .collect();
    if resolved.is_empty() {
        return Err(Error::new(
            Kind::Unavailable,
            "host_key_proof_unreachable",
            format!("host key_proof_endpoint {endpoint} resolved to no addresses"),
        ));
    }
    // Fail closed if ANY resolved A/AAAA record points to a non-public address.
    for addr in &resolved {
        if !is_allowed_key_proof_ip(addr.ip()) {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                format!(
                    "host key_proof_endpoint {endpoint} resolved to disallowed non-public IP {}",
                    addr.ip()
                ),
            ));
        }
    }
    Ok(resolved)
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
        || url.path() != KEY_PROOF_PATH
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            format!(
                "host key_proof_endpoint {trimmed:?} must be an https:// URL with exact path {KEY_PROOF_PATH} and no credentials, query, or fragment"
            ),
        ));
    }
    match url.host() {
        Some(Host::Ipv4(ip)) => {
            if !is_allowed_key_proof_ip(IpAddr::V4(ip)) {
                return Err(Error::new(
                    Kind::Validation,
                    "host_key_proof_invalid",
                    format!("host key_proof_endpoint {trimmed:?} targets disallowed non-public IP {ip}"),
                ));
            }
        }
        Some(Host::Ipv6(ip)) => {
            if !is_allowed_key_proof_ip(IpAddr::V6(ip)) {
                return Err(Error::new(
                    Kind::Validation,
                    "host_key_proof_invalid",
                    format!("host key_proof_endpoint {trimmed:?} targets disallowed non-public IP {ip}"),
                ));
            }
        }
        Some(Host::Domain(domain)) => {
            let lowered = domain.to_ascii_lowercase();
            let is_localhost = lowered == "localhost" || lowered.ends_with(".localhost");
            if is_localhost && !cfg!(test) {
                return Err(Error::new(
                    Kind::Validation,
                    "host_key_proof_invalid",
                    format!("host key_proof_endpoint {trimmed:?} must not target localhost"),
                ));
            }
        }
        None => {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                format!("host key_proof_endpoint {trimmed:?} is missing a host"),
            ));
        }
    }
    Ok(url)
}

/// Returns `true` iff `ip` is a globally routable public unicast IP (blocks loopback, RFC1918,
/// link-local/metadata, ULA, CGNAT, unspecified, multicast, broadcast, and reserved ranges).
fn is_public_unicast_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_unicast_v4(v4),
        IpAddr::V6(v6) => is_public_unicast_v6(v6),
    }
}

fn is_public_unicast_v4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    let is_this_network = o[0] == 0;
    let is_rfc1918 = o[0] == 10
        || (o[0] == 172 && (o[1] & 0xF0) == 16)
        || (o[0] == 192 && o[1] == 168);
    let is_cgnat = o[0] == 100 && (o[1] & 0xC0) == 64;
    let is_loopback = o[0] == 127;
    let is_link_local = o[0] == 169 && o[1] == 254;
    let is_ietf_proto = o[0] == 192 && o[1] == 0 && o[2] == 0;
    let is_doc = (o[0] == 192 && o[1] == 0 && o[2] == 2)
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113);
    let is_benchmark = o[0] == 198 && (o[1] & 0xFE) == 18;
    let is_multicast_or_reserved = o[0] >= 224;
    !(is_this_network
        || is_rfc1918
        || is_cgnat
        || is_loopback
        || is_link_local
        || is_ietf_proto
        || is_doc
        || is_benchmark
        || is_multicast_or_reserved)
}

fn is_public_unicast_v6(v6: Ipv6Addr) -> bool {
    if let Some(mapped_v4) = v6.to_ipv4_mapped() {
        return is_public_unicast_v4(mapped_v4);
    }
    // Reject deprecated IPv4-compatible IPv6 addresses (`::a.b.c.d`, RFC 4291).
    if v6.to_ipv4().is_some() {
        return false;
    }
    let seg = v6.segments();
    let is_unspecified = v6.is_unspecified();
    let is_loopback = v6.is_loopback();
    let is_multicast = (seg[0] & 0xFF00) == 0xFF00;
    let is_ula = (seg[0] & 0xFE00) == 0xFC00;
    let is_link_local = (seg[0] & 0xFFC0) == 0xFE80;
    let is_site_local = (seg[0] & 0xFFC0) == 0xFEC0;
    let is_discard = seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0;
    let is_doc = seg[0] == 0x2001 && seg[1] == 0x0DB8;
    let is_teredo = seg[0] == 0x2001 && seg[1] == 0x0000;
    let is_6to4 = seg[0] == 0x2002;
    let is_nat64 = seg[0] == 0x0064 && seg[1] == 0xFF9B;
    !(is_unspecified
        || is_loopback
        || is_multicast
        || is_ula
        || is_link_local
        || is_site_local
        || is_discard
        || is_doc
        || is_teredo
        || is_6to4
        || is_nat64)
}

fn is_allowed_key_proof_ip(ip: IpAddr) -> bool {
    if cfg!(test) && ip.is_loopback() {
        return true;
    }
    is_public_unicast_ip(ip)
}

#[derive(Debug)]
struct KeyProofVerifier {
    provider: Arc<CryptoProvider>,
    leaf_mldsa65_pk: Arc<OnceLock<Vec<u8>>>,
    leaf_cert_der: Arc<OnceLock<Vec<u8>>>,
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
        if self.leaf_mldsa65_pk.set(pk).is_err()
            || self.leaf_cert_der.set(end_entity.as_ref().to_vec()).is_err()
        {
            return Err(rustls::Error::General(
                "duplicate TLS server certificate verification".into(),
            ));
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::PeerIncompatible(
            rustls::PeerIncompatible::Tls12NotOffered,
        ))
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
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use hyper::body::Incoming;
    use hyper_util::{
        rt::{TokioExecutor, TokioIo},
        server::conn::auto,
        service::TowerToHyperService,
    };
    use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer, pem::PemObject as _};
    use tokio_rustls::TlsAcceptor;

    /// Pure PQ-TLS (`MLKEM1024` + `ML_DSA_65`) mock host serving `POST /v1/host/key-proof` for
    /// tests, using the exact same wire format, single-use `seal_nonce`, and `ML-KEM-1024`
    /// decapsulation as a real host.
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
            server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
            let acceptor = TlsAcceptor::from(Arc::new(server_cfg));

            let host_id_s = host_id.to_owned();
            let kem_key_id_s = kem_key_id.clone();
            let kem_pk_c = kem_pk.clone();
            let kem_for_route = kem.clone();
            let app = Router::new().route(
                "/v1/host/key-proof",
                post(move |Json(req): Json<HostKeyProofRequest>| {
                    let host_id_s = host_id_s.clone();
                    let kem_key_id_s = kem_key_id_s.clone();
                    let kem_pk_c = kem_pk_c.clone();
                    let identity_kp = identity_kp.clone();
                    let identity_pk = identity_pk.clone();
                    let kem_for_route = kem_for_route.clone();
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
                        let seal_nonce = kem_for_route.mint_seal_nonce().unwrap();
                        let msg = build_key_proof_message(
                            &host_id_s,
                            &kem_key_id_s,
                            &kem_pk_c,
                            &challenge,
                            &seal_nonce,
                        );
                        let sig = signing_kp.sign(&msg).unwrap();
                        Json(HostKeyProofResponse {
                            host_id: host_id_s,
                            kem_key_id: kem_key_id_s,
                            kem_public_key_b64: STANDARD.encode(&kem_pk_c),
                            identity_public_key_b64: STANDARD.encode(&reported_pk),
                            challenge_b64: STANDARD.encode(challenge),
                            seal_nonce_b64: STANDARD.encode(seal_nonce),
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
            creator_public_key: &str,
        ) -> Result<[u8; VOLUME_KEY_BYTES], String> {
            self.kem
                .unseal_volume_key(sealed_b64, scoped_volume_id, &self.host_id, creator_public_key)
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

    #[test]
    fn endpoint_validation_blocks_ssrf_ips_and_non_exact_paths() {
        // Non-exact paths, HTTP, queries, fragments, credentials MUST fail.
        for bad_url in [
            "http://93.184.216.34:8444/v1/host/key-proof",
            "https://93.184.216.34:8444/v1/host/key-proof/",
            "https://93.184.216.34:8444/admin",
            "https://93.184.216.34:8444/v1/host/key-proof?foo=1",
            "https://93.184.216.34:8444/v1/host/key-proof#frag",
            "https://user:pass@93.184.216.34:8444/v1/host/key-proof",
            // Non-public IPv4 / IPv6 literals MUST fail even under #[cfg(test)]!
            "https://169.254.169.254/v1/host/key-proof",
            "https://10.0.0.1:8444/v1/host/key-proof",
            "https://172.16.0.1:8444/v1/host/key-proof",
            "https://192.168.1.1:8444/v1/host/key-proof",
            "https://100.64.0.1:8444/v1/host/key-proof",
            "https://0.0.0.0:8444/v1/host/key-proof",
            "https://224.0.0.1:8444/v1/host/key-proof",
            "https://[fc00::1]:8444/v1/host/key-proof",
            "https://[fe80::1]:8444/v1/host/key-proof",
            "https://[::ffff:169.254.169.254]:8444/v1/host/key-proof",
            "https://[::127.0.0.1]:8444/v1/host/key-proof",
            "https://[::169.254.169.254]:8444/v1/host/key-proof",
            "https://[2002:7f00:1::1]:8444/v1/host/key-proof",
            "https://[2001:0000::1]:8444/v1/host/key-proof",
            "https://[::]:8444/v1/host/key-proof",
        ] {
            assert_eq!(
                validate_endpoint(bad_url).unwrap_err().code,
                "host_key_proof_invalid",
                "expected SSRF/path rejection for {bad_url}"
            );
        }

        // Strict public unicast helper MUST block loopback and IPv4-compatible / 6to4 / Teredo too.
        for bad_ip in [
            "127.0.0.1",
            "::1",
            "::127.0.0.1",
            "::169.254.169.254",
            "2002:7f00:1::1",
            "2001:0000::1",
        ] {
            assert!(
                !is_public_unicast_ip(bad_ip.parse().unwrap()),
                "expected non-public IP rejection for {bad_ip}"
            );
        }
        assert!(is_public_unicast_ip("93.184.216.34".parse().unwrap()));
        assert!(is_public_unicast_ip("2606:2800:220:1:248:1893:25c8:1946".parse().unwrap()));
        assert!(validate_endpoint("https://93.184.216.34:8444/v1/host/key-proof").is_ok());
    }

    #[tokio::test]
    async fn direct_pq_tls_host_proof_pins_identity_seals_and_blocks_mitm_and_fresh_host_bypass() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let hub = Origin::parse("https://hub.example.test").unwrap();
        let creator_kp = MlDsa65Keypair::generate().unwrap();
        let creator_pk = URL_SAFE_NO_PAD.encode(creator_kp.public_key());
        let attacker_kp = MlDsa65Keypair::generate().unwrap();
        let attacker_pk = URL_SAFE_NO_PAD.encode(attacker_kp.public_key());
        let no_trust = BTreeMap::new();

        let vol_key = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("us-east"),
            true,
        )
        .unwrap();
        let scoped = vol_key.scoped_volume_id().unwrap();

        // 1. Direct PQ-TLS verification + TOFU pin on brand-new key (`existing_volume_key = false`).
        let host = MockPqKeyProofHost::spawn("host-01").await;
        let sealed = prove_and_seal(
            &home,
            &hub,
            &host.advertised(Some(scoped.clone())),
            &vol_key,
            &scoped,
            &creator_pk,
            false,
            None,
            &no_trust,
        )
        .await
        .expect("PQ-TLS proof & seal succeeds");

        // Wrong creator_public_key MUST fail AES-GCM unseal (note: unseal burns nonce, so mint another first to prove happy path!).
        let recovered = host
            .unseal(&sealed, &scoped, &creator_pk)
            .expect("host unseals volume key");
        assert_eq!(&recovered, vol_key.key_bytes());
        // Replay of the exact same sealed blob MUST FAIL (single-use seal_nonce burned)!
        assert!(host.unseal(&sealed, &scoped, &creator_pk).is_err());
        assert_eq!(
            HostPinStore::open(&home)
                .pinned(hub.as_str(), "host-01")
                .unwrap()
                .as_deref(),
            Some(host.identity_fp.as_str())
        );

        // Fresh seal with mismatched creator_public_key fails unseal.
        let sealed2 = prove_and_seal(
            &home,
            &hub,
            &host.advertised(Some(scoped.clone())),
            &vol_key,
            &scoped,
            &creator_pk,
            true,
            Some("host-01"),
            &no_trust,
        )
        .await
        .unwrap();
        assert!(host.unseal(&sealed2, &scoped, &attacker_pk).is_err());

        // 2. MITM identity-key substitution on subsequent wake for the same host_id MUST FAIL!
        let mitm_host = MockPqKeyProofHost::spawn("host-01").await;
        let mitm_err = prove_and_seal(
            &home,
            &hub,
            &mitm_host.advertised(Some(scoped.clone())),
            &vol_key,
            &scoped,
            &creator_pk,
            true,
            Some("host-01"),
            &no_trust,
        )
        .await
        .unwrap_err();
        assert_eq!(mitm_err.code, "host_identity_key_changed");

        // 3. Compromised Hub returns a brand-new unpinned host_id ("host-evil-99") for an EXISTING
        //    volume key -> MUST FAIL CLOSED (`host_identity_unpinned`)!
        let evil_host = MockPqKeyProofHost::spawn("host-evil-99").await;
        let evil_err = prove_and_seal(
            &home,
            &hub,
            &evil_host.advertised(Some(scoped.clone())),
            &vol_key,
            &scoped,
            &creator_pk,
            true,
            None,
            &no_trust,
        )
        .await
        .unwrap_err();
        assert_eq!(evil_err.code, "host_identity_unpinned");
        assert_eq!(
            evil_err.metadata.as_ref().unwrap()["host_id"],
            "host-evil-99"
        );

        // 4. Mismatched TLS leaf SPKI vs JSON identity key MUST FAIL!
        let bad_spki = MockPqKeyProofHost::spawn_with_behavior(
            "host-spki",
            MockBehavior::MismatchIdentitySpki,
        )
        .await;
        let mut adv = bad_spki.advertised(Some(scoped.clone()));
        adv.identity_fingerprint_sha256 = None;
        assert_eq!(
            prove_and_seal(
                &home,
                &hub,
                &adv,
                &vol_key,
                &scoped,
                &creator_pk,
                false,
                None,
                &no_trust,
            )
            .await
            .unwrap_err()
            .code,
            "host_key_proof_invalid"
        );

        // 5. Stale / replayed challenge MUST FAIL!
        let bad_chal = MockPqKeyProofHost::spawn_with_behavior(
            "host-chal",
            MockBehavior::ReplayStaleChallenge,
        )
        .await;
        assert_eq!(
            prove_and_seal(
                &home,
                &hub,
                &bad_chal.advertised(Some(scoped.clone())),
                &vol_key,
                &scoped,
                &creator_pk,
                false,
                None,
                &no_trust,
            )
            .await
            .unwrap_err()
            .code,
            "host_key_proof_invalid"
        );
    }
}
