//! Dev mode (`dev = true` and `[calcifer] development_web`): the page's code and its hot reload come from a local Vite, fetched by
//! Calcifer and served as its own page, so a browser only ever talks to Calcifer and Vite forwards nothing. Only Calcifer's own OS
//! account is answered here (the code is this checkout's), and API bodies, credentials, project client-route paths/queries and the
//! browser's Referer never go to Vite.
use std::{net::SocketAddr, sync::Arc};
use axum::{body::Body, extract::{ConnectInfo, Request, State}, http::{HeaderMap, HeaderValue, Method, StatusCode, header}, response::Response};
use hyper_util::rt::TokioIo;
use crate::{api::{self, Api, Refusal}, loopback::Peer};

pub(crate) const HMR_PATH: &str = "/__cozy_hmr";
const NONCE: &str = "__COZY_DEVELOPMENT_NONCE__";
const MAX_HTML: usize = 2 << 20;

const UNAVAILABLE: &str = "development_web_unavailable";
fn unavailable() -> Refusal { api::refuse(::api::error::Kind::Unavailable, UNAVAILABLE, "The configured Vite development server is not answering") }

/// Said once an outage: Vite stopped answering and the page built into this cozy is served (cl-1087).
static FELL_BACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether `refusal` is Vite not answering: the page built into this cozy stands in for it.
pub(super) fn down(refusal: &Refusal) -> bool {
    refusal.0.code == UNAVAILABLE
}

/// The built page answers in Vite's place: said once until Vite answers again (`answered`).
pub(super) fn fell_back(address: SocketAddr) {
    if !FELL_BACK.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!("Vite at {address} isn't answering: serving the page built into this cozy, which may be older than the checkout");
    }
}

/// Vite answered: a later outage is said again.
pub(super) fn answered() {
    FELL_BACK.store(false, std::sync::atomic::Ordering::Relaxed);
}
fn no_store(headers: &mut HeaderMap) {
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
}
fn cacheable_module(path: &str) -> bool {
    path.starts_with("/node_modules/.vite/deps/") || path.starts_with("/src/")
}
pub(super) fn resource(path: &str) -> bool {
    matches!(path, "/@react-refresh" | "/assets/NOTICES.txt")
        || ["/src/", "/node_modules/", "/@vite/", "/@id/", "/@fs/"].iter().any(|prefix| path.starts_with(prefix))
}

fn query(query: Option<&str>) -> String {
    let mut kept = url::form_urlencoded::Serializer::new(String::new());
    for (key, value) in url::form_urlencoded::parse(query.unwrap_or_default().as_bytes()) {
        let valid = match key.as_ref() {
            "t" => !value.is_empty() && value.len() <= 20 && value.bytes().all(|byte| byte.is_ascii_digit()),
            "v" => !value.is_empty() && value.len() <= 16 && value.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "import" | "direct" | "raw" | "url" | "worker" | "sharedworker" => value.is_empty(),
            _ => false,
        };
        if valid { kept.append_pair(&key, &value); }
    }
    let result = kept.finish();
    if result.is_empty() { result } else { format!("?{result}") }
}

/// Backoff schedule (ms, ~1.5 s total) while waiting for Vite's single-threaded Node.js loop
/// to call `accept()` on a newly connected loopback socket so Linux `sock_diag` sees `inode != 0`
/// instead of returning transient `no_socket` under parallel ES module bursts.
const VITE_PEER_RETRY_MS: &[u64] = &[5, 10, 15, 25, 40, 50, 50, 50, 100, 100, 100, 100, 200, 200, 200, 200];

/// Connects to the configured loopback Vite dev server and verifies via the kernel socket table
/// (`tcp_peer_user`) that the listening socket belongs to Calcifer's own OS account before any
/// HTTP request or HMR upgrade is sent (cl-1406 CS-4). Shared by both `http` and `upgrade`.
async fn connect_vite(address: SocketAddr) -> Result<tokio::net::TcpStream, Refusal> {
    let socket = tokio::net::TcpStream::connect(address).await.map_err(|_| unavailable())?;
    let connected = std::time::SystemTime::now();
    let peer = socket.peer_addr().map_err(|_| unavailable())?;
    let local = socket.local_addr().map_err(|_| unavailable())?;
    let mut last_err = "lookup_failed";
    for attempt in 0..=VITE_PEER_RETRY_MS.len() {
        match crate::loopback::verify_own_socket_peer(peer, local, connected).await {
            Ok(()) => return Ok(socket),
            Err("no_socket") if attempt < VITE_PEER_RETRY_MS.len() => {
                last_err = "no_socket";
                tokio::time::sleep(std::time::Duration::from_millis(VITE_PEER_RETRY_MS[attempt])).await;
            }
            // Asked while Vite accepts it, Linux can name the socket before its owner (13 of 269,638 connections): asked again, it's right.
            Err("other_account") if last_err != "other_account" => last_err = "other_account",
            Err(why) => {
                last_err = why;
                break;
            }
        }
    }
    tracing::warn!(%address, reason = last_err, "refusing Vite dev server not owned by Calcifer's account");
    Err(unavailable())
}

pub(super) async fn http(api: &Arc<Api>, address: SocketAddr, request: Request, client_route: bool) -> Result<Response, Refusal> {
    let peer = request.extensions().get::<ConnectInfo<Peer>>().map(|info| info.0.clone()).ok_or_else(unavailable)?;
    crate::loopback::own_user(&peer).await?;
    if request.uri().path().starts_with("/v1") || !matches!(*request.method(), Method::GET | Method::HEAD) || !client_route && !resource(request.uri().path()) {
        return Err(api::refuse(::api::error::Kind::NotFound, "unknown_route", "Calcifer does not serve this development resource"));
    }
    let path = request.uri().path();
    let cacheable = !client_route && cacheable_module(path);
    let target = if client_route { "/".to_owned() } else { format!("{}{}", path, query(request.uri().query())) };
    // Start with no caller headers. In particular no bearer, media/session secret, cookie,
    // project header, Origin or Referer can enter this development-code stream.
    let css = request.headers().get(header::ACCEPT).and_then(|value| value.to_str().ok()).is_some_and(|value| value.contains("text/css"));
    let accept = if client_route { "text/html" } else if css { "text/css" } else { "*/*" };
    let mut builder = axum::http::Request::builder()
        .method(request.method().clone())
        .uri(&target)
        .header(header::HOST, address.to_string())
        .header(header::ACCEPT, accept)
        .header(header::CONNECTION, "close");
    if cacheable && let Some(if_none_match) = request.headers().get(header::IF_NONE_MATCH) {
        builder = builder.header(header::IF_NONE_MATCH, if_none_match.clone());
    }
    let outgoing = builder.body(Body::empty()).map_err(|_| unavailable())?;
    let socket = connect_vite(address).await?;
    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(socket)).await.map_err(|_| unavailable())?;
    tokio::spawn(async move { let _ = connection.await; });
    let upstream = sender.send_request(outgoing).await.map_err(|_| unavailable())?;
    let status = upstream.status();
    if status.is_redirection() && status != StatusCode::NOT_MODIFIED { return Err(unavailable()); }
    let cache_control = cacheable.then(|| upstream.headers().get(header::CACHE_CONTROL).cloned()).flatten();
    let etag = cacheable.then(|| upstream.headers().get(header::ETAG).cloned()).flatten();
    let media = upstream.headers().get(header::CONTENT_TYPE).cloned();
    let html = status != StatusCode::NOT_MODIFIED
        && media.as_ref().and_then(|v| v.to_str().ok()).is_some_and(|value| value.starts_with("text/html"))
        && *request.method() != Method::HEAD;
    let body = Body::new(upstream.into_body());
    let mut response = if status == StatusCode::NOT_MODIFIED {
        Response::new(Body::empty())
    } else if html {
        let bytes = axum::body::to_bytes(body, MAX_HTML).await.map_err(|_| unavailable())?;
        let mut random = [0u8; 24];
        getrandom::fill(&mut random).map_err(|_| unavailable())?;
        let nonce = hex::encode(random);
        let body = String::from_utf8(bytes.to_vec()).map_err(|_| unavailable())?.replace(NONCE, &nonce);
        let listener = api.browser_address.get().ok_or_else(unavailable)?;
        let policy = format!("default-src 'none'; script-src 'self' 'wasm-unsafe-eval' 'nonce-{nonce}'; style-src 'self' 'nonce-{nonce}'; img-src 'self' blob: data:; media-src 'self' blob:; font-src 'self'; connect-src 'self' ws://{listener}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'");
        let mut response = Response::new(Body::from(body));
        response.headers_mut().insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_str(&policy).map_err(|_| unavailable())?);
        response
    } else { Response::new(body) };
    *response.status_mut() = status;
    if let Some(media) = media {
        response.headers_mut().insert(header::CONTENT_TYPE, media);
    } else if status != StatusCode::NOT_MODIFIED {
        response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"));
    }
    if cacheable && (status.is_success() || status == StatusCode::NOT_MODIFIED) {
        response.headers_mut().insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
        if let Some(value) = etag {
            response.headers_mut().insert(header::ETAG, value);
        }
        if let Some(value) = cache_control {
            response.headers_mut().insert(header::CACHE_CONTROL, value);
        } else {
            response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        }
    } else {
        no_store(response.headers_mut());
    }
    Ok(response)
}

/// The hot reload socket, by `/v1`'s rule: Calcifer's account and its own page, whose exact `Origin` the guard required.
pub(super) async fn upgrade(State(api): State<Arc<Api>>, ConnectInfo(peer): ConnectInfo<Peer>, mut request: Request) -> Result<Response, Refusal> {
    let (method, path, headers) = (request.method(), request.uri().path(), request.headers());
    crate::loopback::admitted(&api, &peer, method, path, HMR_PATH, headers).await?;
    let address = api.development_web.get().ok_or_else(unavailable)?;
    let protocol = request.headers().get(header::SEC_WEBSOCKET_PROTOCOL).and_then(|value| value.to_str().ok()).filter(|value| matches!(*value, "vite-hmr" | "vite-ping")).ok_or_else(unavailable)?;
    if request.headers().get(header::UPGRADE).and_then(|value| value.to_str().ok()).is_none_or(|value| !value.eq_ignore_ascii_case("websocket")) { return Err(unavailable()); }
    let mut builder = axum::http::Request::builder().method(Method::GET).uri(HMR_PATH)
        .header(header::HOST, address.to_string()).header(header::CONNECTION, "Upgrade").header(header::UPGRADE, "websocket")
        .header(header::SEC_WEBSOCKET_PROTOCOL, protocol);
    for key in [header::SEC_WEBSOCKET_KEY, header::SEC_WEBSOCKET_VERSION] {
        builder = builder.header(&key, request.headers().get(&key).ok_or_else(unavailable)?);
    }
    // The proxy is a native client of the fixed Vite backend: omit all browser headers and
    // queries, including Vite's own non-Cozy token. Incoming Host/Origin already passed guard.
    let upstream = builder.body(Body::empty()).map_err(|_| unavailable())?;
    let socket = connect_vite(*address).await?;
    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(socket)).await.map_err(|_| unavailable())?;
    tokio::spawn(async move { let _ = connection.with_upgrades().await; });
    let mut response = sender.send_request(upstream).await.map_err(|_| unavailable())?;
    if response.status() != StatusCode::SWITCHING_PROTOCOLS { return Err(unavailable()); }
    let downstream = hyper::upgrade::on(&mut request);
    let upstream = hyper::upgrade::on(&mut response);
    tokio::spawn(async move {
        if let (Ok(client), Ok(server)) = tokio::join!(downstream, upstream) {
            let _ = tokio::io::copy_bidirectional(&mut TokioIo::new(client), &mut TokioIo::new(server)).await;
        }
    });
    let mut answer = Response::new(Body::empty());
    *answer.status_mut() = StatusCode::SWITCHING_PROTOCOLS;
    for key in [header::CONNECTION, header::UPGRADE, header::SEC_WEBSOCKET_ACCEPT, header::SEC_WEBSOCKET_PROTOCOL] {
        if let Some(value) = response.headers().get(&key) { answer.headers_mut().insert(key, value.clone()); }
    }
    no_store(answer.headers_mut());
    Ok(answer)
}
