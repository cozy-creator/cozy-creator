use super::auth::Authority;
use crate::machine::receipt::{self, Readiness};
use hyper_util::{
    rt::{TokioExecutor, TokioIo, TokioTimer},
    server::conn::auto,
    service::TowerToHyperService,
};
use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::Semaphore;
use tokio_rustls::{rustls, TlsAcceptor};

/// Maximum duration allowed for an inbound TLS handshake before closing the socket.
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
/// Maximum duration allowed for an HTTP/1.1 client to finish sending request headers.
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Cap on simultaneous in-flight pre-auth TLS handshakes (prevents unauthenticated FD/task DoS).
const MAX_PRE_AUTH_HANDSHAKES: usize = 64;
/// Cap on simultaneous open TCP connections on the machine API listener.
const MAX_CONCURRENT_CONNS: usize = 512;

/// Lazily-bound LAN listener controller for standalone `cozy machine serve` on a local machine
/// that initially bound loopback because no peers were admitted yet.
pub(crate) struct RemotePairListener {
    pub configured_listen_host: Option<std::net::IpAddr>,
    pub worker_port: Option<u16>,
    pub handle: std::sync::Mutex<Option<tokio::task::AbortHandle>>,
}

/// Who the machine is, from its first moment: what it answers with while it starts (`booting`).
pub(crate) struct Leaf {
    pub authority: Authority,
    pub cert_pem: String,
    pub key_pem: String,
    pub cert_der: Vec<u8>,
    pub readiness: Arc<Readiness>,
    pub started_at_ms: u64,
}

impl Leaf {
    /// The pod or computer machine: its lifetime files under the machine root, keys from its
    /// grant (a rental's Hub answer replaces them) and this boot's readiness receipt.
    pub(crate) fn machine(
        worker_id: Option<String>,
        rental: bool,
        keys: super::auth::Keys,
        lifetime: crate::machine::identity::Lifetime,
        readiness: Arc<Readiness>,
    ) -> std::io::Result<Self> {
        let fingerprint = api::ids::Digest::of(&lifetime.cert_der).to_string();
        let worker_id = worker_id.unwrap_or_else(|| fingerprint.clone());
        Ok(Self {
            authority: Authority {
                worker_id,
                fingerprint,
                rental,
                boot_id: lifetime.boot_id,
                keys,
            },
            cert_pem: lifetime.cert_pem,
            key_pem: lifetime.key_pem,
            cert_der: lifetime.cert_der,
            readiness,
            started_at_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(std::io::Error::other)?
                .as_millis() as u64,
        })
    }
}

/// The machine as its API serves it.
pub(crate) struct MachineIdentity {
    pub authority: Authority,
    pub cert_pem: String,
    pub key_pem: String,
    pub cert_der: Vec<u8>,
    pub readiness: Arc<Readiness>,
    pub started_at_ms: u64,
    /// Its idle ledger.
    pub lifecycle: Arc<crate::machine::lifecycle::Lifecycle>,
    /// The Hubs this machine is registered with: (origin, worker id there).
    pub hubs: Vec<(String, String)>,
    pub updates: Arc<crate::machine::update::Updates>,
    /// The WebRTC listener: `cozy/1` for browsers (ICE-TCP).
    pub webrtc: Option<std::net::TcpListener>,
    /// Where browsers reach it; Status reports it with the port `serve` bound.
    pub player: crate::machine::player::Reach,
    /// The address `serve` bound it on.
    pub(crate) webrtc_bound: Option<std::net::SocketAddr>,
    /// Separate browser-compatible ephemeral DTLS cert for `cozy/1` WebRTC playback (browsers do
    /// not yet support ML-DSA DTLS, so WebRTC never reuses the machine's ML-DSA-65 TLS leaf).
    pub(crate) webrtc_cert: std::sync::OnceLock<str0m::config::DtlsCert>,
    /// The store's directory; Status reports its filesystem.
    pub store: std::path::PathBuf,
    /// Where the store's logs rotate, and where Engine's own log rolls.
    pub store_logs: std::path::PathBuf,
    pub logs: std::path::PathBuf,
    /// The GPUs this boot measured, which its readiness receipt names.
    pub gpus: Vec<receipt::Gpu>,
    /// Why a GPU of this computer is not among them.
    pub gpu_problems: Vec<String>,
    /// The most memory each of them offers (`machine.gpu_memory_limit`).
    pub gpu_memory_limit: Option<u64>,
    /// Tests only: recorded GPU readings its live gauges replay in place of its GPUs' own (`machine.gpu_samples`, cl-1191).
    pub gpu_samples: Option<std::path::PathBuf>,
    /// `shared` or `dedicated` (`machine.mode`, else by its lifetime).
    pub mode: &'static str,
    /// The engines before this one that can't exit, each until it does (cl-977).
    pub stuck: Arc<crate::machine::stuck::Before>,
    /// Why nothing can run here (cl-977).
    pub broken: Option<api::machine::Broken>,
    /// Non-loopback candidate `host:port` endpoints where peers can reach this machine
    /// (LAN first, then Tailscale/WireGuard CGNAT, then optional public address).
    pub reach_addresses: Arc<std::sync::RwLock<Vec<String>>>,
    /// Cozy home (`~/.cozy`), used to persist paired peers to `keys/peers.json`.
    pub home: platform::paths::Home,
    /// In-memory single-use pairing offers (`POST /v1/pair/offer`, `POST /v1/pair/claim`).
    pub pairing: Arc<crate::machine::pair::PairingStore>,
    /// Persistent zero-knowledge encrypted project vault store (`<engine_root>/vaults/`).
    /// `Some` only on local machines with `machine.vault_enabled = true`; always `None` on rentals.
    pub vault_store: Option<Arc<crate::vault_store::VaultStore>>,
    /// Lazily-bound LAN listener controller for first pairing under standalone `cozy machine serve`.
    pub remote_pair_listener: Option<Arc<RemotePairListener>>,
}

impl MachineIdentity {
    /// Lazily generates (once per boot) a browser-compatible ephemeral DTLS certificate for the
    /// `cozy/1` WebRTC listener, separate from the machine's pure FIPS 204 `ML-DSA-65` TLS leaf.
    pub(crate) fn webrtc_dtls_cert(&self) -> std::io::Result<&str0m::config::DtlsCert> {
        if let Some(cert) = self.webrtc_cert.get() {
            return Ok(cert);
        }
        let generated = str0m::crypto::from_feature_flags()
            .dtls_provider
            .generate_certificate()
            .ok_or_else(|| std::io::Error::other("str0m could not generate WebRTC DTLS certificate"))?;
        let _ = self.webrtc_cert.set(generated);
        Ok(self.webrtc_cert.get().expect("initialized above"))
    }
}

pub(crate) async fn serve(
    listener: tokio::net::TcpListener,
    mut identity: MachineIdentity,
    runs: Arc<crate::runs::Runs>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let port = listener.local_addr()?.port();
    let readiness = identity.readiness.clone();
    let webrtc = match identity.webrtc.take() {
        Some(listener) => {
            listener.set_nonblocking(true)?;
            Some(tokio::net::TcpListener::from_std(listener)?)
        }
        None => None,
    };
    identity.webrtc_bound = match &webrtc {
        Some(listener) => Some(listener.local_addr()?),
        None => None,
    };
    let mut measured = MeasuredIdentity::of(&identity);
    measured.webrtc_port = identity.webrtc_bound.map(|bound| bound.port());
    tokio::spawn(prove_readiness(port, readiness, measured));
    let identity = Arc::new(identity);
    if let Some(listener) = webrtc {
        let media = super::cozy1::Media::new(identity.clone(), runs.clone())?;
        tokio::spawn(super::cozy1::serve(media, listener));
    }
    serve_http(listener, identity, runs).await
}

/// Owns a spawned `cozy/1` WebRTC listener task and its [`super::cozy1::Media`] state so
/// in-process shutdown can synchronously drop `MachineIdentity` + `Runs` (and thus `Store` /
/// `OwnerLock`) without waiting for Tokio to poll the aborted listener task.
pub(crate) struct WebRtcHandle {
    abort: tokio::task::AbortHandle,
    media: Arc<super::cozy1::Media>,
}

impl WebRtcHandle {
    pub(crate) fn close(self) {
        self.media.close();
        self.abort.abort();
    }
}

/// Spawns the `cozy/1` direct WebRTC player listener for `identity` and `runs` on the current
/// Tokio runtime, returning a [`WebRtcHandle`] for clean synchronous teardown.
pub(crate) fn spawn_webrtc(
    identity: Arc<MachineIdentity>,
    runs: Arc<crate::runs::Runs>,
    listener: std::net::TcpListener,
) -> std::io::Result<WebRtcHandle> {
    listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(listener)?;
    let media = super::cozy1::Media::new(identity, runs)?;
    let abort = tokio::spawn(super::cozy1::serve(media.clone(), listener)).abort_handle();
    Ok(WebRtcHandle { abort, media })
}

fn http_builders() -> (
    Arc<auto::Builder<TokioExecutor>>,
    Arc<auto::Builder<TokioExecutor>>,
) {
    // No HTTP/2 PING judges a client: one this busy machine answers late is not dead. TCP
    // keepalive (`live`) keeps NAT mappings open through a quiet run and ends a connection whose
    // client's host is gone (its runs go on; a client attaches again).
    let mut http = auto::Builder::new(TokioExecutor::new());
    http.http1()
        .timer(TokioTimer::new())
        .header_read_timeout(HEADER_READ_TIMEOUT);
    http.http2().timer(TokioTimer::new());

    let mut http1 = auto::Builder::new(TokioExecutor::new()).http1_only();
    http1
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(HEADER_READ_TIMEOUT);
    (Arc::new(http), Arc::new(http1))
}

/// Serves the pinned-TLS HTTP/2 + HTTP/1.1 machine API on `listener` using a shared
/// `identity` and `runs` table.
pub(crate) async fn serve_http(
    listener: tokio::net::TcpListener,
    identity: Arc<MachineIdentity>,
    runs: Arc<crate::runs::Runs>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let tls = TlsAcceptor::from(Arc::new(tls(&identity.key_pem, &identity.cert_der)?));
    let service = TowerToHyperService::new(super::http::router(identity, runs));
    let (http, http1) = http_builders();
    let conns = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS));
    let handshakes = Arc::new(Semaphore::new(MAX_PRE_AUTH_HANDSHAKES));
    // Its connections end with it: one another computer keeps open holds `runs`, and a stop waits for that.
    let mut connections = tokio::task::JoinSet::new();
    let mut failed = 0u64;
    loop {
        let stream = match listener.accept().await {
            Ok((stream, _)) => {
                if failed > 0 {
                    tracing::warn!(target: crate::config::MACHINE, "the listener accepts connections again, after {failed} failed accepts");
                    failed = 0;
                }
                stream
            }
            // Out of descriptors, say: accept fails again at once, so pause rather than spin. Said
            // once a streak: while it lasts no client or Hub reaches this machine (th-373).
            Err(error) => {
                if failed == 0 {
                    tracing::warn!(target: crate::config::MACHINE, "the listener cannot accept connections, so nothing reaches this machine: {error}");
                }
                failed += 1;
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let Ok(conn_permit) = conns.clone().try_acquire_owned() else {
            drop(stream);
            continue;
        };
        let Ok(hs_permit) = handshakes.clone().try_acquire_owned() else {
            drop(conn_permit);
            drop(stream);
            continue;
        };
        live(&stream);
        while connections.try_join_next().is_some() {}
        let (tls, http, http1, service) =
            (tls.clone(), http.clone(), http1.clone(), service.clone());
        connections.spawn(async move {
            let _conn_permit = conn_permit;
            let tls_res = tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, tls.accept(stream)).await;
            drop(hs_permit);
            if let Ok(Ok(stream)) = tls_res {
                let openers = Arc::new(crate::sealed_vault::Openers::default());
                let service = hyper::service::service_fn(move |mut request: hyper::Request<hyper::body::Incoming>| {
                    request.extensions_mut().insert(openers.clone());
                    hyper::service::Service::call(&service, request)
                });
                if stream.get_ref().1.alpn_protocol() == Some(b"http/1.1".as_slice()) {
                    let _ = http1.serve_connection(TokioIo::new(stream), service).await;
                } else {
                    let _ = http.serve_connection(TokioIo::new(stream), service).await;
                }
            }
        });
    }
}

/// TCP keepalive: a probe after this long without a packet, then again this often, `PROBES` times.
const LIVENESS: Duration = Duration::from_secs(20);
const PROBES: u32 = 3;

/// A starting machine's step, which `booting` answers until the API serves.
pub(crate) struct Boot {
    /// Its step, and since when.
    step: std::sync::Mutex<(&'static str, std::time::Instant)>,
    progress: std::sync::atomic::AtomicU64,
}

impl Boot {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self { step: std::sync::Mutex::new(("starting", std::time::Instant::now())), progress: Default::default() })
    }

    /// The machine moved on to `step`: progress, whatever the step.
    pub(crate) fn at(&self, step: &'static str) {
        *self.step.lock().unwrap() = (step, std::time::Instant::now());
        self.progress.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn now(&self) -> super::v1::Booting {
        let (step, since) = *self.step.lock().unwrap();
        super::v1::Booting {
            step: step.into(),
            progress: self.progress.load(std::sync::atomic::Ordering::Relaxed),
            on_step_ms: Some(since.elapsed().as_millis() as u64),
        }
    }
}

/// Answers `GET /v1/status` with the machine's identity and boot step (no receipt yet), and
/// everything else `machine_booting`, until the caller aborts it and `serve` takes the listener:
/// the machine answers before it does anything slow, so a watcher hears a slow start, never
/// silence.
pub(crate) fn booting(
    listener: std::net::TcpListener,
    identity: &Leaf,
    boot: Arc<Boot>,
    keeps_projects: bool,
) -> std::io::Result<impl std::future::Future<Output = std::io::Result<()>> + Send + 'static> {
    use axum::{
        http::{header, HeaderMap, StatusCode},
        response::IntoResponse,
        routing::get,
        Json, Router,
    };
    let tls = TlsAcceptor::from(Arc::new(tls(&identity.key_pem, &identity.cert_der)?));
    let authority = identity.authority.clone();
    let frame = super::v1::StatusFrame {
        node: super::v1::NodeStatus {
            protocol_version: super::v1::NODE_PROTOCOL_VERSION,
            worker_id: identity.authority.worker_id.clone(),
            version: ::api::version().into(),
            commit: api::commit().into(),
            phase: super::v1::NodePhase::Booting,
            capabilities: vec![super::v1::node_cap::FINGERPRINT_AUTH_V1.into()],
            keeps_projects,
            ..Default::default()
        },
        boot_id: identity.authority.boot_id.clone(),
        ..Default::default()
    };
    let app = Router::new()
        .route(super::v1::path::STATUS, get(move |headers: HeaderMap| {
            let frame = super::v1::StatusFrame { booting: Some(boot.now()), ..frame.clone() };
            let authority = authority.clone();
            async move {
                if !authority.rental {
                    let Some(token) = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.strip_prefix(super::capability::SCHEME))
                    else {
                        let error = api::error::Error::credential(
                            "capability_absent",
                            "the call carries no Cozy-Cap",
                        );
                        return (StatusCode::UNAUTHORIZED, Json(api::error::Envelope { error }))
                            .into_response();
                    };
                    let now = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs() as i64);
                    if let Err(refusal) = authority.verify(token, now, "") {
                        let code = match refusal {
                            super::capability::Refusal::Expired => "capability_expired",
                            _ => "capability_invalid",
                        };
                        let error = api::error::Error::credential(code, refusal.to_string());
                        return (StatusCode::UNAUTHORIZED, Json(api::error::Envelope { error }))
                            .into_response();
                    }
                }
                Json(frame).into_response()
            }
        }))
        .fallback(|| async {
            let error = api::error::Error::unavailable("machine_booting", "the machine is starting; ask again once it serves");
            (StatusCode::SERVICE_UNAVAILABLE, Json(api::error::Envelope { error }))
        })
        .layer(axum::middleware::from_fn(super::http::date_header_middleware));
    let service = TowerToHyperService::new(app);
    let (http, http1) = http_builders();
    let conns = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS));
    let handshakes = Arc::new(Semaphore::new(MAX_PRE_AUTH_HANDSHAKES));
    Ok(async move {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        // Its connections end with it: one a client keeps open (Calcifer's HTTP/2) must not go on
        // answering `machine_booting` after the API serves; closed, the client dials the API.
        let mut connections = tokio::task::JoinSet::new();
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            };
            while connections.try_join_next().is_some() {}
            let Ok(conn_permit) = conns.clone().try_acquire_owned() else {
                drop(stream);
                continue;
            };
            let Ok(hs_permit) = handshakes.clone().try_acquire_owned() else {
                drop(conn_permit);
                drop(stream);
                continue;
            };
            live(&stream);
            let (tls, http, http1, service) =
                (tls.clone(), http.clone(), http1.clone(), service.clone());
            connections.spawn(async move {
                let _conn_permit = conn_permit;
                let tls_res = tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, tls.accept(stream)).await;
                drop(hs_permit);
                if let Ok(Ok(stream)) = tls_res {
                    if stream.get_ref().1.alpn_protocol() == Some(b"http/1.1".as_slice()) {
                        let _ = http1.serve_connection(TokioIo::new(stream), service).await;
                    } else {
                        let _ = http.serve_connection(TokioIo::new(stream), service).await;
                    }
                }
            });
        }
    })
}

/// The machine's leaf, offering HTTP/2 for control and HTTP/1.1 for bulk lanes.
pub(crate) fn tls(key_pem: &str, cert_der: &[u8]) -> std::io::Result<rustls::ServerConfig> {
    use rustls::pki_types::{pem::PemObject, PrivateKeyDer};
    let key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes())
        .map_err(|e| std::io::Error::other(format!("the machine leaf's private key: {e}")))?;
    let leaf = rustls::pki_types::CertificateDer::from(cert_der.to_vec());
    let provider = api::tls::pq_crypto_provider();
    let mut config = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .and_then(|config| config.with_no_client_auth().with_single_cert(vec![leaf], key))
        .map_err(std::io::Error::other)?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(config)
}

/// Nagle off, as Go's net package sets every TCP connection: a response's small trailing frames
/// otherwise wait for the ACK of the frames before them, one round trip each on a far link. TCP
/// keepalive, whose probes the client's kernel answers however busy its process is, ends a
/// connection whose client vanished.
fn live(stream: &tokio::net::TcpStream) {
    let _ = stream.set_nodelay(true);
    #[cfg(unix)]
    keepalive(stream);
    #[cfg(target_os = "linux")]
    little_unsent(stream);
}

/// Bytes count as a rental's use as they're handed to the kernel (`Lifecycle::transferred`), so what it holds unsent is bytes the idle
/// clock has already counted. Left to itself it can hold a lot: session 41816382607's clock stopped 139 s before a 1000 KiB/s reader's last
/// byte. A reader slow enough to take over 15 minutes on what's left would lose its pod with the file's tail unsent. With this, session
/// 41911501719's stopped 14 s before it, on another host. 4 MiB is plenty for a fast link between two wakeups.
#[cfg(target_os = "linux")]
fn little_unsent(stream: &tokio::net::TcpStream) {
    let _ = socket2::SockRef::from(stream).set_tcp_notsent_lowat(4 << 20);
}

#[cfg(unix)]
fn keepalive(stream: &tokio::net::TcpStream) {
    use rustix::net::sockopt::{set_socket_keepalive, set_tcp_keepcnt, set_tcp_keepidle, set_tcp_keepintvl};
    let _ = set_socket_keepalive(stream, true);
    let _ = set_tcp_keepidle(stream, LIVENESS);
    let _ = set_tcp_keepintvl(stream, LIVENESS);
    let _ = set_tcp_keepcnt(stream, PROBES);
    // Nothing is probed while something sent waits to be acknowledged, as an open stream's comments do. Linux then goes on for 15 minutes.
    // It also ends a connection whose other end is alive and reads nothing for that long.
    #[cfg(target_os = "linux")]
    let _ = rustix::net::sockopt::set_tcp_user_timeout(stream, (LIVENESS * (1 + PROBES)).as_millis() as u32);
}

struct MeasuredIdentity {
    fingerprint: String,
    rental: bool,
    boot_id: String,
    cert_der: Vec<u8>,
    webrtc_port: Option<u16>,
    gpus: Vec<receipt::Gpu>,
}
impl MeasuredIdentity {
    fn of(identity: &MachineIdentity) -> Self {
        Self {
            fingerprint: identity.authority.fingerprint.clone(),
            rental: identity.authority.rental,
            boot_id: identity.authority.boot_id.clone(),
            cert_der: identity.cert_der.clone(),
            webrtc_port: None,
            gpus: identity.gpus.clone(),
        }
    }
}

/// Observes this listener as the Hub requires and seals the result once. A retained envelope
/// of this boot is kept as is; a measurement that contradicts it is reported, never signed.
async fn prove_readiness(port: u16, readiness: Arc<Readiness>, id: MeasuredIdentity) {
    let listener_bound = crate::machine::probe::presents_leaf(port, &id.cert_der).await;
    let foreign_credential_refused =
        crate::machine::probe::refuses_foreign_capability(port, &id.cert_der, &id.fingerprint, id.rental).await;
    let gpus = match readiness.measures_gpus() {
        false => vec![],
        true => id.gpus,
    };
    let result = readiness.seal(
        receipt::Measured {
            boot_id: &id.boot_id,
            worker_port: port,
            cert_der: &id.cert_der,
            gpus,
            listener_bound,
            foreign_credential_refused,
            webrtc_port: id.webrtc_port,
        }
        .payload(),
    );
    match result {
        Ok(true) => tracing::info!(target: crate::config::MACHINE, "readiness sealed (listener {listener_bound}, foreign capability refused {foreign_credential_refused})"),
        Ok(false) => tracing::info!(target: crate::config::MACHINE, "this boot's retained readiness still holds"),
        Err(error) => {
            // A service that cannot prove its boot ends, so its parent restarts or rolls it back
            // and whoever launched it hears the reason, instead of waiting on a machine that
            // will never be ready.
            tracing::error!(target: crate::config::MACHINE, "readiness not proved: {error}");
            crate::machine::supervise::leave(78);
        }
    }
}

#[cfg(test)]
mod pq_tls_tests {
    use super::*;
    use rustls::{
        client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
        crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider},
        pki_types::{CertificateDer, ServerName, UnixTime},
        ClientConfig, DigitallySignedStruct, NamedGroup, ServerConfig, SignatureScheme,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_rustls::TlsConnector;

    #[derive(Debug)]
    struct PinnedLeafVerifier {
        expected_der: Vec<u8>,
        provider: Arc<CryptoProvider>,
    }

    impl ServerCertVerifier for PinnedLeafVerifier {
        fn verify_server_cert(
            &self,
            end_entity: &CertificateDer<'_>,
            _: &[CertificateDer<'_>],
            _: &ServerName<'_>,
            _: &[u8],
            _: UnixTime,
        ) -> Result<ServerCertVerified, rustls::Error> {
            if end_entity.as_ref() == self.expected_der.as_slice() {
                Ok(ServerCertVerified::assertion())
            } else {
                Err(rustls::Error::General("leaf mismatch".into()))
            }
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

    fn client_config_for(provider: Arc<CryptoProvider>, expected_der: &[u8]) -> Arc<ClientConfig> {
        Arc::new(
            ClientConfig::builder_with_provider(provider.clone())
                .with_protocol_versions(&[&rustls::version::TLS13])
                .expect("TLS 1.3")
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(PinnedLeafVerifier {
                    expected_der: expected_der.to_vec(),
                    provider,
                }))
                .with_no_client_auth(),
        )
    }

    async fn loopback_handshake(
        server_cfg: Arc<ServerConfig>,
        client_cfg: Arc<ClientConfig>,
    ) -> Result<(Option<NamedGroup>, Option<NamedGroup>), String> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let acceptor = TlsAcceptor::from(server_cfg);

        let server_task = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.map_err(|e| e.to_string())?;
            let mut tls_stream = acceptor.accept(tcp).await.map_err(|e| e.to_string())?;
            let kx = tls_stream
                .get_ref()
                .1
                .negotiated_key_exchange_group()
                .map(|g| g.name());
            let mut buf = [0u8; 4];
            tls_stream.read_exact(&mut buf).await.map_err(|e| e.to_string())?;
            assert_eq!(&buf, b"ping");
            tls_stream.write_all(b"pong").await.map_err(|e| e.to_string())?;
            tls_stream.flush().await.map_err(|e| e.to_string())?;
            Ok::<_, String>(kx)
        });

        let tcp = tokio::net::TcpStream::connect(addr)
            .await
            .map_err(|e| e.to_string())?;
        let server_name = ServerName::try_from(api::machine::SERVER_NAME).unwrap();
        let mut client_tls = TlsConnector::from(client_cfg)
            .connect(server_name, tcp)
            .await
            .map_err(|e| e.to_string())?;
        let client_kx = client_tls
            .get_ref()
            .1
            .negotiated_key_exchange_group()
            .map(|g| g.name());
        client_tls.write_all(b"ping").await.map_err(|e| e.to_string())?;
        client_tls.flush().await.map_err(|e| e.to_string())?;
        let mut reply = [0u8; 4];
        client_tls.read_exact(&mut reply).await.map_err(|e| e.to_string())?;
        assert_eq!(&reply, b"pong");

        let server_kx = server_task.await.map_err(|e| e.to_string())??;
        Ok((client_kx, server_kx))
    }

    #[tokio::test]
    async fn loopback_tls13_negotiates_pure_mlkem1024_and_mldsa65_and_refuses_ecc() {
        let dir = tempfile::tempdir().unwrap();
        let layout = crate::machine::grant::Layout::new(dir.path(), None);
        let lifetime = crate::machine::identity::open(&layout).unwrap();

        // 1) Engine's real `server::tls()` (ML-DSA-65 leaf + pure PQ provider) + pure PQ client
        //    must negotiate pure FIPS 203 `NamedGroup::MLKEM1024` AND `ML_DSA_65` (ZERO ECC!).
        let engine_server_cfg = Arc::new(tls(&lifetime.key_pem, &lifetime.cert_der).unwrap());
        let pq_client_cfg = client_config_for(api::tls::pq_crypto_provider(), &lifetime.cert_der);
        let (client_kx, server_kx) = loopback_handshake(engine_server_cfg.clone(), pq_client_cfg)
            .await
            .expect("Pure PQ TLS 1.3 handshake must succeed");
        assert_eq!(client_kx, Some(NamedGroup::MLKEM1024));
        assert_eq!(server_kx, Some(NamedGroup::MLKEM1024));

        // 2) Classical-only ECC client (`X25519` only) MUST be refused (zero ECC fallback!).
        let mut classical_provider = rustls::crypto::aws_lc_rs::default_provider();
        classical_provider.kx_groups = vec![rustls::crypto::aws_lc_rs::kx_group::X25519];
        let classical_client_cfg =
            client_config_for(Arc::new(classical_provider), &lifetime.cert_der);
        assert!(
            loopback_handshake(engine_server_cfg, classical_client_cfg)
                .await
                .is_err(),
            "pure PQ TLS 1.3 server must refuse classical ECC-only KX"
        );
    }
}
