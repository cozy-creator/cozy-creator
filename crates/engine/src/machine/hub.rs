//! The Hub's worker API as this machine (`api::hub`), HTTPS to the granted origin (public roots
//! plus the granted CA): rental authority, the speed report and release. Each request is signed by
//! the machine's leaf key, which the Hub pinned when it reached the machine at its provider's address.
use super::grant::HubGrant;
use ::api::{
    hub::{types, Credential, WorkerSigner},
    machine::capability::MlDsa65VerifyingKey,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use std::{
    io,
    sync::{
        atomic::{AtomicI64, Ordering},
        Arc,
    },
    time::Duration,
};

pub(crate) struct Hub {
    grant: HubGrant,
    sign: WorkerSigner,
    client: ::api::hub::Client,
    /// When the Hub last answered anything (0: never in this process), whichever client it answered.
    contact_ms: Arc<AtomicI64>,
    /// Signed seconds added to local Unix time when signing worker-authenticated requests to this Hub
    /// (`worker.clock_skew` resync, th-439), shared between the main client and `for_check_ins`.
    clock_offset_s: Arc<AtomicI64>,
}

#[derive(Debug)]
pub(crate) enum Refusal {
    /// 401 `worker.ended`: the rental behind this pod is over, for good.
    Ended,
    /// Any other 401/403: the Hub denies this attempt's authority now, saying why.
    Denied(String),
    /// 425 `worker.not_ready`: the Hub has not reached this machine yet.
    NotReady,
    /// Unreachable, slow or any other answer: proves nothing either way. With how long the answer
    /// said to wait.
    Transport(String, Option<Duration>),
}

impl Hub {
    pub(crate) fn new(grant: HubGrant, sign: WorkerSigner) -> io::Result<Self> {
        let http = crate::hub::rental_http(grant.ca_der.as_deref()).map_err(|e| io::Error::other(e.0))?;
        Ok(Self::with(
            grant,
            sign,
            http,
            Arc::new(AtomicI64::new(0)),
            Arc::new(AtomicI64::new(0)),
        ))
    }

    fn with(
        grant: HubGrant,
        sign: WorkerSigner,
        http: reqwest::Client,
        contact_ms: Arc<AtomicI64>,
        clock_offset_s: Arc<AtomicI64>,
    ) -> Self {
        let credential = Credential::Worker { id: grant.worker_id.clone(), sign: sign.clone() };
        let client = ::api::hub::Client::connect(&grant.origin, http, credential)
            .with_worker_clock_offset(clock_offset_s.clone());
        Self { client, grant, sign, contact_ms, clock_offset_s }
    }

    /// The same Hub for check-ins, on a client of their own (`crate::hub::check_in_http`), whose answers count as contact here too.
    pub(crate) fn for_check_ins(&self) -> io::Result<Self> {
        let http = crate::hub::check_in_http(self.grant.ca_der.as_deref()).map_err(|e| io::Error::other(e.0))?;
        Ok(Self::with(
            self.grant.clone(),
            self.sign.clone(),
            http,
            self.contact_ms.clone(),
            self.clock_offset_s.clone(),
        ))
    }

    #[cfg(test)]
    pub(crate) fn clock_offset_s(&self) -> i64 {
        self.clock_offset_s.load(Ordering::Acquire)
    }

    /// When the Hub itself last answered this machine, whatever it said; 0: never in this process.
    pub(crate) fn contact_ms(&self) -> i64 {
        self.contact_ms.load(Ordering::Acquire)
    }

    /// An answer, or a refusal the Hub made, is contact. An unreachable Hub is not, nor a proxy's
    /// page in its place (`http_<status>`, no Hub envelope: `no available server` when it is down),
    /// so a pod still ends itself through the outage that page stands for.
    fn heard<T>(&self, answer: Result<T, ::api::hub::Error>) -> Result<T, Refusal> {
        let contact = match &answer {
            Ok(_) => true,
            Err(::api::hub::Error::Hub { code, .. }) => !code.starts_with("http_"),
            Err(_) => false,
        };
        if contact {
            self.contact_ms
                .store(super::lifecycle::now_ms(), Ordering::Release);
        }
        answer.map_err(|error| match error {
            ::api::hub::Error::Hub { status: 401, code, .. } if code == "worker.ended" => Refusal::Ended,
            error @ ::api::hub::Error::Hub { status: 401 | 403, .. } => Refusal::Denied(error.to_string()),
            ::api::hub::Error::Hub { status: 425, .. } => Refusal::NotReady,
            ::api::hub::Error::Call(why) | ::api::hub::Error::Unreached(why) => Refusal::Transport(format!("reach Tensorhub: {why}"), None),
            other => {
                let wait = other.stated_wait();
                Refusal::Transport(other.to_string(), wait)
            }
        })
    }

    /// The rental's current authorized FIPS 204 `ML-DSA-65` keys and their lease, and the floor it holds its first download to.
    pub(crate) async fn authorized_keys(&self) -> Result<(Vec<MlDsa65VerifyingKey>, Duration, Option<types::WorkerLinkFloor>), Refusal> {
        let answer = self.client.get_worker_authorized_keys().await;
        let document = self.heard(answer)?;
        let invalid = || Refusal::Transport("rental authority metadata is invalid".into(), None);
        if document.worker_id != self.grant.worker_id
            || !(1..=3600).contains(&document.lease_seconds)
        {
            return Err(invalid());
        }
        // The lease is the only source of whom this machine admits: a key it cannot read is skipped
        // and said, never a reason to admit nobody.
        let keys = (document.authorized_keys.iter())
            .filter_map(|spelled| {
                let key = (URL_SAFE_NO_PAD.decode(spelled).ok())
                    .and_then(|raw| MlDsa65VerifyingKey::from_bytes(&raw).ok());
                if key.is_none() {
                    tracing::warn!("the Hub's lease names a key that is not an ML-DSA-65 public key; it is not admitted: {spelled}");
                }
                key
            })
            .collect();
        Ok((keys, Duration::from_secs(document.lease_seconds as u64), document.link_floor))
    }

    /// What this machine measured of its host (`machine::speed`). A Hub from before the route
    /// answers 404, which is no refusal.
    pub(crate) async fn report_speed(
        &self,
        download: Option<types::WorkerDownload>,
        cpu: Option<types::WorkerProbe>,
        gpu_heat: Option<types::WorkerGpuHeat>,
        gpu_power: Option<types::WorkerGpuPower>,
    ) -> Result<(), Refusal> {
        let report = types::WorkerSpeedReport { worker_id: self.grant.worker_id.clone(), download, cpu, gpu_heat, gpu_power, slow_link: None };
        match self.client.report_worker_speed(&report).await {
            Err(::api::hub::Error::Hub { status: 404, .. }) => Ok(()),
            answer => self.heard(answer),
        }
    }

    /// This rental's first download, held under its lease's floor over `seconds` (`machine::speed`): whether the Hub is placing
    /// it on another host. Its renter waits on the answer, so a Hub that doesn't answer, or fails, is asked again (1 s, doubling,
    /// `ATTEMPTS` in all); its refusal stands.
    pub(crate) async fn report_slow_link(&self, bytes: u64, seconds: f64) -> Result<bool, Refusal> {
        const ATTEMPTS: u32 = 5;
        let slow_link = Some(types::WorkerSlowLink { bytes, seconds });
        let report = types::WorkerSpeedReport { worker_id: self.grant.worker_id.clone(), slow_link, ..Default::default() };
        let mut pause = Duration::from_secs(1);
        for attempt in 1.. {
            let answer = self.client.report_worker_slow_link(&report).await;
            // 425: the Hub has not made this rental ready yet, and will.
            let again = |failure: &&::api::hub::Error| failure.retry() || matches!(failure, ::api::hub::Error::Hub { status: 425, .. });
            let Some(failure) = answer.as_ref().err().filter(again).filter(|_| attempt < ATTEMPTS) else {
                return self.heard(answer).map(|answer| answer.replacing);
            };
            let wait = failure.stated_wait().unwrap_or(pause);
            tracing::info!("the Hub has not taken this host's slow link (attempt {attempt} of {ATTEMPTS}): {failure}; asking again in {} s", wait.as_secs());
            tokio::time::sleep(wait).await;
            pause *= 2;
        }
        unreachable!("the last attempt returns")
    }

    /// Ends this rental's allocation, for `cause` if nothing can run here; acceptance is the Hub's 204.
    pub(crate) async fn release(&self, cause: Option<&str>) -> Result<(), Refusal> {
        let answer = self.client.release_worker_rental(&self.grant.worker_id, cause).await;
        self.heard(answer)
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ended => write!(f, "the Hub says this rental has ended"),
            Self::Denied(why) => write!(f, "the Hub denied this rental's authority: {why}"),
            Self::NotReady => write!(f, "the Hub says this rental is not ready yet"),
            Self::Transport(detail, _) => write!(f, "{detail}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{grant::Layout, identity};
    use aws_lc_rs::signature::{self, KeyPair as _};
    use rustls::pki_types::{pem::PemObject, PrivatePkcs8KeyDer};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const SKEW_WINDOW_S: u64 = 300;
    const WORKER_ID: &str = "wrk_th439_test";

    #[derive(Clone)]
    enum SkewMode {
        /// Exact TensorHub `4ee8de53` wire format: JSON `server_time` + matching HTTP `Date`.
        BodyAndDate,
        /// JSON omits `server_time`; HTTP `Date` header carries the Hub's clock.
        DateHeaderOnly,
        /// JSON carries a malformed or out-of-range `server_time` (even if `Date` is present).
        MalformedServerTime(serde_json::Value),
        /// Neither `server_time` nor HTTP `Date` is present.
        MissingBoth,
        /// JSON omits `server_time` and HTTP `Date` carries `raw_date`.
        CustomDateOnly(String),
        /// Always return `401 worker.clock_skew` with a valid `server_time` (even on retry).
        AlwaysReject,
    }

    struct MockHubState {
        hub_clock_delta_s: AtomicI64,
        requests: AtomicUsize,
        verified_timestamps: Mutex<Vec<u64>>,
        mode: SkewMode,
    }

    fn local_unix_s() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_secs() as i64
    }

    fn format_http_date(unix_s: i64) -> String {
        jiff::Timestamp::from_second(unix_s)
            .expect("timestamp")
            .strftime("%a, %d %b %Y %H:%M:%S GMT")
            .to_string()
    }

    fn mint_real_worker_signer() -> (WorkerSigner, Vec<u8>) {
        let root = tempfile::tempdir().expect("tempdir");
        let layout = Layout::new(root.path(), None);
        let lifetime = identity::open(&layout).expect("identity::open");
        let signer = identity::worker_signer(&lifetime.key_pem).expect("worker_signer");
        let pkcs8 =
            PrivatePkcs8KeyDer::from_pem_slice(lifetime.key_pem.as_bytes()).expect("pkcs8");
        let key_pair = signature::PqdsaKeyPair::from_pkcs8(
            &signature::ML_DSA_65_SIGNING,
            pkcs8.secret_pkcs8_der(),
        )
        .expect("ML-DSA-65 keypair");
        (signer, key_pair.public_key().as_ref().to_vec())
    }

    async fn spawn_mock_hub(
        pub_key: Vec<u8>,
        hub_clock_delta_s: i64,
        mode: SkewMode,
    ) -> (String, Arc<MockHubState>, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let origin = format!("http://{}", listener.local_addr().expect("addr"));
        let state = Arc::new(MockHubState {
            hub_clock_delta_s: AtomicI64::new(hub_clock_delta_s),
            requests: AtomicUsize::new(0),
            verified_timestamps: Mutex::new(Vec::new()),
            mode,
        });
        let server_state = state.clone();
        let handle = tokio::spawn(async move {
            let verifier = signature::UnparsedPublicKey::new(&signature::ML_DSA_65, &pub_key);
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 2048];
                let header_end = loop {
                    match stream.read(&mut chunk).await {
                        Ok(0) | Err(_) => break None,
                        Ok(n) => {
                            buf.extend_from_slice(&chunk[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break Some(pos + 4);
                            }
                        }
                    }
                };
                let Some(header_end) = header_end else {
                    continue;
                };
                let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                let content_length: usize = head
                    .lines()
                    .filter_map(|line| line.split_once(':'))
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                    .and_then(|(_, v)| v.trim().parse().ok())
                    .unwrap_or(0);
                while buf.len() < header_end + content_length {
                    match stream.read(&mut chunk).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                }
                let body = &buf[header_end..buf.len().min(header_end + content_length)];
                let mut request_line = head.lines().next().unwrap_or_default().split_whitespace();
                let method = request_line.next().unwrap_or_default();
                let uri = request_line.next().unwrap_or_default();
                let header = |name: &str| -> String {
                    head.lines()
                        .skip(1)
                        .filter_map(|line| line.split_once(':'))
                        .find(|(k, _)| k.eq_ignore_ascii_case(name))
                        .map(|(_, v)| v.trim().to_owned())
                        .unwrap_or_default()
                };

                server_state.requests.fetch_add(1, Ordering::SeqCst);

                let worker_id = header("x-cozy-worker-id");
                let signed_unix: u64 = header("x-cozy-worker-time").parse().unwrap_or(0);
                let sig_raw = URL_SAFE_NO_PAD
                    .decode(header("x-cozy-worker-signature"))
                    .unwrap_or_default();
                let message =
                    ::api::hub::worker_message(method, uri, &worker_id, signed_unix, body);

                // Verify real ML-DSA-65 signature BEFORE checking clock skew (exact TensorHub order).
                if worker_id != WORKER_ID || verifier.verify(&message, &sig_raw).is_err() {
                    let err_body = r#"{"error":{"code":"worker.unauthorized","message":"bad signature","remedy":""}}"#;
                    let response = format!(
                        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        err_body.len(),
                        err_body
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    continue;
                }

                server_state
                    .verified_timestamps
                    .lock()
                    .unwrap()
                    .push(signed_unix);

                let hub_now = local_unix_s() + server_state.hub_clock_delta_s.load(Ordering::SeqCst);
                let skewed = signed_unix.abs_diff(hub_now as u64) > SKEW_WINDOW_S;
                let force_reject = matches!(server_state.mode, SkewMode::AlwaysReject);

                if skewed || force_reject {
                    let (json_body, date_hdr) = match &server_state.mode {
                        SkewMode::BodyAndDate | SkewMode::AlwaysReject => (
                            serde_json::json!({
                                "error": {
                                    "code": "worker.clock_skew",
                                    "message": format!("the request was signed at {signed_unix}; the Hub reads {hub_now}"),
                                    "remedy": "set the machine's clock",
                                    "server_time": hub_now,
                                }
                            })
                            .to_string(),
                            Some(format_http_date(hub_now)),
                        ),
                        SkewMode::DateHeaderOnly => (
                            serde_json::json!({
                                "error": {
                                    "code": "worker.clock_skew",
                                    "message": format!("the request was signed at {signed_unix}; the Hub reads {hub_now}"),
                                    "remedy": "set the machine's clock",
                                }
                            })
                            .to_string(),
                            Some(format_http_date(hub_now)),
                        ),
                        SkewMode::MalformedServerTime(bad_val) => (
                            serde_json::json!({
                                "error": {
                                    "code": "worker.clock_skew",
                                    "message": "clock skew",
                                    "remedy": "set the machine's clock",
                                    "server_time": bad_val,
                                }
                            })
                            .to_string(),
                            Some(format_http_date(hub_now)),
                        ),
                        SkewMode::MissingBoth => (
                            serde_json::json!({
                                "error": {
                                    "code": "worker.clock_skew",
                                    "message": "clock skew",
                                    "remedy": "set the machine's clock",
                                }
                            })
                            .to_string(),
                            None,
                        ),
                        SkewMode::CustomDateOnly(raw_date) => (
                            serde_json::json!({
                                "error": {
                                    "code": "worker.clock_skew",
                                    "message": "clock skew",
                                    "remedy": "set the machine's clock",
                                }
                            })
                            .to_string(),
                            Some(raw_date.clone()),
                        ),
                    };
                    let date_line = date_hdr
                        .map(|d| format!("Date: {d}\r\n"))
                        .unwrap_or_default();
                    let response = format!(
                        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n{date_line}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                        json_body.len(),
                        json_body
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    continue;
                }

                let response = match (method, uri) {
                    ("GET", "/v1/worker/rental/authorized-keys") => {
                        let ok_body = serde_json::json!({
                            "worker_id": WORKER_ID,
                            "authorized_keys": [],
                            "lease_seconds": 30,
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nDate: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            format_http_date(hub_now),
                            ok_body.len(),
                            ok_body
                        )
                    }
                    ("POST", "/v1/worker/rental/release") => format!(
                        "HTTP/1.1 204 No Content\r\nDate: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        format_http_date(hub_now)
                    ),
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_owned(),
                };
                let _ = stream.write_all(response.as_bytes()).await;
            }
        });
        (origin, state, handle)
    }

    fn make_hub(origin: String, sign: WorkerSigner) -> Hub {
        let grant = HubGrant {
            origin,
            worker_id: WORKER_ID.to_owned(),
            ca_der: None,
            object_hosts: Vec::new(),
        };
        Hub::new(grant, sign).expect("Hub::new")
    }

    #[tokio::test]
    async fn clock_skew_ahead_10m_syncs_retries_once_and_persists_across_clients() {
        let (signer, pub_key) = mint_real_worker_signer();
        // Pod is +10m ahead of the Hub (Hub clock is local - 600s).
        let (origin, state, server) = spawn_mock_hub(pub_key, -600, SkewMode::BodyAndDate).await;
        let hub = make_hub(origin, signer);
        let check_ins = hub.for_check_ins().expect("for_check_ins");

        let (keys, lease, _) = check_ins
            .authorized_keys()
            .await
            .expect("check-in succeeds after single clock-sync retry");
        assert!(keys.is_empty());
        assert_eq!(lease, Duration::from_secs(30));
        assert_eq!(state.requests.load(Ordering::SeqCst), 2);
        assert!(
            (-605..=-595).contains(&check_ins.clock_offset_s()),
            "expected offset near -600s, got {}",
            check_ins.clock_offset_s()
        );
        assert_eq!(hub.clock_offset_s(), check_ins.clock_offset_s());

        // Subsequent check-in lands on the first try using the persisted offset.
        check_ins
            .authorized_keys()
            .await
            .expect("subsequent check-in succeeds on first try");
        assert_eq!(state.requests.load(Ordering::SeqCst), 3);

        // Sibling Hub client shares the synced offset and lands on the first try too.
        hub.release(None)
            .await
            .expect("release via sibling Hub client succeeds on first try");
        assert_eq!(state.requests.load(Ordering::SeqCst), 4);
        assert_eq!(state.verified_timestamps.lock().unwrap().len(), 4);

        server.abort();
    }

    #[tokio::test]
    async fn clock_skew_behind_10m_syncs_and_updates_cleanly_on_later_drift() {
        let (signer, pub_key) = mint_real_worker_signer();
        // Pod is -10m behind the Hub (Hub clock is local + 600s).
        let (origin, state, server) = spawn_mock_hub(pub_key, 600, SkewMode::BodyAndDate).await;
        let hub = make_hub(origin, signer);

        hub.authorized_keys()
            .await
            .expect("check-in succeeds after single clock-sync retry");
        assert_eq!(state.requests.load(Ordering::SeqCst), 2);
        assert!(
            (595..=605).contains(&hub.clock_offset_s()),
            "expected offset near +600s, got {}",
            hub.clock_offset_s()
        );

        // Subsequent check-in succeeds on first try.
        hub.authorized_keys()
            .await
            .expect("subsequent check-in succeeds on first try");
        assert_eq!(state.requests.load(Ordering::SeqCst), 3);

        // Later clock jump: Hub clock moves to local - 900s (stored +600s is now 25m off).
        state.hub_clock_delta_s.store(-900, Ordering::SeqCst);
        hub.authorized_keys()
            .await
            .expect("re-syncs cleanly when later worker.clock_skew arrives");
        assert_eq!(state.requests.load(Ordering::SeqCst), 5);
        assert!(
            (-905..=-895).contains(&hub.clock_offset_s()),
            "expected updated offset near -900s, got {}",
            hub.clock_offset_s()
        );

        hub.authorized_keys()
            .await
            .expect("follow-up check-in succeeds on first try");
        assert_eq!(state.requests.load(Ordering::SeqCst), 6);

        server.abort();
    }

    #[tokio::test]
    async fn clock_skew_falls_back_to_http_date_header_when_server_time_absent() {
        let (signer, pub_key) = mint_real_worker_signer();
        let (origin, state, server) =
            spawn_mock_hub(pub_key, -600, SkewMode::DateHeaderOnly).await;
        let hub = make_hub(origin, signer);

        hub.authorized_keys()
            .await
            .expect("check-in syncs from HTTP Date header when server_time is absent");
        assert_eq!(state.requests.load(Ordering::SeqCst), 2);
        assert!(
            (-605..=-595).contains(&hub.clock_offset_s()),
            "expected offset near -600s from Date header, got {}",
            hub.clock_offset_s()
        );

        hub.authorized_keys()
            .await
            .expect("subsequent check-in succeeds on first try");
        assert_eq!(state.requests.load(Ordering::SeqCst), 3);

        server.abort();
    }

    #[tokio::test]
    async fn clock_skew_ignores_malformed_or_out_of_range_server_time_without_retrying() {
        let (signer, pub_key) = mint_real_worker_signer();
        let invalid_modes = [
            SkewMode::MalformedServerTime(serde_json::json!(0)),
            SkewMode::MalformedServerTime(serde_json::json!(1_699_999_999)),
            SkewMode::MalformedServerTime(serde_json::json!(-600)),
            SkewMode::MalformedServerTime(serde_json::json!(9_999_999_999_i64)),
            SkewMode::MalformedServerTime(serde_json::json!("2026-12-17T00:00:00Z")),
            SkewMode::MalformedServerTime(serde_json::json!(1_797_531_000.5)),
            SkewMode::MissingBoth,
            SkewMode::CustomDateOnly("not-an-http-date".to_owned()),
            SkewMode::CustomDateOnly("Sun, 06 Nov 1994 08:49:37 GMT".to_owned()),
        ];

        for mode in invalid_modes {
            let (origin, state, server) = spawn_mock_hub(pub_key.clone(), -600, mode).await;
            let hub = make_hub(origin, signer.clone());

            let err = hub
                .authorized_keys()
                .await
                .expect_err("invalid server_time must be refused without retrying");
            assert!(
                matches!(err, Refusal::Denied(_)),
                "expected Refusal::Denied, got {err:?}"
            );
            assert_eq!(
                state.requests.load(Ordering::SeqCst),
                1,
                "must not retry when server_time / Date is invalid or missing"
            );
            assert_eq!(hub.clock_offset_s(), 0, "clock offset must remain 0");
            server.abort();
        }
    }

    #[tokio::test]
    async fn clock_skew_retries_at_most_once_when_server_keeps_rejecting() {
        let (signer, pub_key) = mint_real_worker_signer();
        let (origin, state, server) = spawn_mock_hub(pub_key, -600, SkewMode::AlwaysReject).await;
        let hub = make_hub(origin, signer);

        let err = hub
            .authorized_keys()
            .await
            .expect_err("persistent rejection must fail after single retry");
        assert!(matches!(err, Refusal::Denied(_)));
        assert_eq!(
            state.requests.load(Ordering::SeqCst),
            2,
            "must attempt initial request + exactly one immediate retry"
        );

        server.abort();
    }
}
