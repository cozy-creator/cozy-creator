//! Who may talk to Calcifer on this computer (design/calcifer-access.md, cl-985). There are no sessions: each request is judged
//! alone. Every one needs a loopback peer and a single valid `Host` naming the listener it reached; an `Origin`, if sent, must be
//! a single valid header matching that Host, and a WebSocket must send one. `/v1` (media and streams too) and the dev page also need
//! the peer's OS account to be Calcifer's (`own_user`).
//!
//! Security boundary: the kernel peer-UID check (`own_user`) is the OS-level isolation boundary against other local accounts. Within
//! the same OS account, non-browser processes running as the same UID can already read the `0600` lock record or send arbitrary
//! headers; `Sec-Fetch-Site: same-origin` defends against browsers' cross-origin pages, extensions, and typed URLs (`none`), which
//! browsers cannot forge. Duplicate or non-UTF-8 `Host`, `Origin`, and `Sec-Fetch-Site` headers fail closed.
//! The page's own files need only the Host: they hold no secret, and go out with `frame-ancestors 'none'`.
use std::{
    net::SocketAddr,
    sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}},
    time::{Duration, Instant, SystemTime},
};

use axum::{
    extract::connect_info::Connected,
    http::{HeaderMap, Method, header},
    serve::IncomingStream,
};
use api::error::{Error, Kind};
use platform::net::User;
use tokio::{net::TcpListener, sync::OnceCell};

use crate::api::{Api, Refusal, bearer, refuse};

/// Who's at the other end of a connection: its address, the listener it reached, and its OS account, asked of the kernel when a
/// request first needs it and kept for the connection's life.
#[derive(Clone, Debug)]
pub(crate) struct Peer {
    pub(crate) addr: SocketAddr,
    pub(crate) local: Option<SocketAddr>,
    /// When it was accepted: no process started after it made it (Windows names a connection by its maker's pid).
    accepted: SystemTime,
    user: Arc<OnceCell<(Result<User, &'static str>, Duration)>>,
}

impl Connected<IncomingStream<'_, TcpListener>> for Peer {
    fn connect_info(stream: IncomingStream<'_, TcpListener>) -> Self {
        Peer { addr: *stream.remote_addr(), local: stream.io().local_addr().ok(), accepted: SystemTime::now(), user: Arc::default() }
    }
}

impl Peer {
    async fn user(&self) -> Result<&User, &'static str> {
        let (peer, local, accepted) = (self.addr, self.local, self.accepted);
        let found = self.user.get_or_init(|| async move {
            let began = Instant::now();
            (lookup(peer, local, accepted).await, began.elapsed())
        });
        found.await.0.as_ref().map_err(|why| *why)
    }
}

async fn lookup(peer: SocketAddr, local: Option<SocketAddr>, accepted: SystemTime) -> Result<User, &'static str> {
    let local = local.ok_or("no_listener")?;
    // The cheap answer first, which waits for no turn: another account filling the turns can't hold back the owner's browser.
    let quick = tokio::task::spawn_blocking(move || platform::net::tcp_peer_user_quick(peer, local, accepted)).await.map_err(|_| "lookup_failed")?;
    if let Some(found) = quick {
        return found;
    }
    // A few at a time: macOS's full lookup reads every socket of this account's processes, Windows' every connection, Linux's
    // /proc fallback (netlink closed) every socket.
    let _turn = LOOKUPS.acquire().await.map_err(|_| "lookup_failed")?;
    tokio::task::spawn_blocking(move || platform::net::tcp_peer_user(peer, local, accepted)).await.map_err(|_| "lookup_failed")?
}

/// Tests only (`[calcifer] diagnostics`): each answer says what its checks took, as `Server-Timing` (guard, admit, peer: the
/// connection's one lookup).
pub(crate) static TIMING: AtomicBool = AtomicBool::new(false);

/// What `admit` took, for the guard to say.
#[derive(Clone, Default)]
pub(crate) struct Timing(Arc<AtomicU64>);

impl Timing {
    pub(crate) fn admitted(&self, took: Duration) {
        self.0.store(u64::try_from(took.as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
    }

    /// `guard;dur=…, admit;dur=…, peer;dur=…`, in milliseconds.
    pub(crate) fn header(&self, guard: Duration, peer: &Peer) -> Option<axum::http::HeaderValue> {
        let ms = |nanos: u128| nanos as f64 / 1e6;
        let mut said = format!("guard;dur={:.4}", ms(guard.as_nanos()));
        let admit = self.0.load(Ordering::Relaxed);
        if admit > 0 {
            said.push_str(&format!(", admit;dur={:.4}", ms(u128::from(admit))));
        }
        if let Some((_, took)) = peer.user.get() {
            said.push_str(&format!(", peer;dur={:.4}", ms(took.as_nanos())));
        }
        axum::http::HeaderValue::from_str(&said).ok()
    }
}

/// How many connections' peers are looked up at once.
static LOOKUPS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);

/// Whether `localhost` is Calcifer's: it holds `[::1]` on its port as well as 127.0.0.1, so no other account can take ::1 there
/// and answer `localhost` (browsers try ::1 first). Where ::1 can't be had, only `127.0.0.1` names Calcifer.
pub(crate) static LOCALHOST: AtomicBool = AtomicBool::new(false);

/// What sent a `/v1` request: Calcifer's own page, a program with the lock record's bearer (this computer's cozy), or an app with one of
/// the owner's API keys (`api_keys.rs`) and the one project it works in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Client {
    Page,
    Native,
    App { project: String },
}

/// The account Calcifer runs as, read once.
pub(crate) fn own() -> Option<&'static User> {
    static OWN: std::sync::OnceLock<Option<User>> = std::sync::OnceLock::new();
    OWN.get_or_init(User::current).as_ref()
}

enum Single<'a> {
    Absent,
    Present(&'a str),
    Invalid,
}

/// Reads a security-sensitive header strictly: fails closed (`Invalid`) on duplicate values or non-UTF-8 bytes.
fn single<'a>(headers: &'a HeaderMap, name: impl header::AsHeaderName) -> Single<'a> {
    let mut values = headers.get_all(name).iter();
    let Some(first) = values.next() else {
        return Single::Absent;
    };
    if values.next().is_some() {
        return Single::Invalid;
    }
    match first.to_str() {
        Ok(text) => Single::Present(text),
        Err(_) => Single::Invalid,
    }
}

fn websocket(headers: &HeaderMap) -> bool {
    headers
        .get_all(header::UPGRADE)
        .iter()
        .any(|value| value.to_str().is_ok_and(|value| value.eq_ignore_ascii_case("websocket")))
}

/// The listener's own names, `127.0.0.1:<port>` (`[::1]:<port>` on IPv6) and, where Calcifer holds both, `localhost:<port>`: the only
/// `Host` a request may name. A rebinding page's `Host` is its own name, and one that names another port isn't this Calcifer.
fn own_host(host: &str, local: Option<SocketAddr>) -> bool {
    let Some(local) = local else { return false };
    let address = if local.is_ipv6() { "[::1]" } else { "127.0.0.1" };
    let port = local.port();
    host == format!("{address}:{port}") || (LOCALHOST.load(Ordering::Relaxed) && host == format!("localhost:{port}"))
}

/// Every request's checks: a loopback peer, a single valid `Host` matching this listener, and (if present) a single valid `Origin`
/// matching that Host (required on a WebSocket). Duplicate or non-UTF-8 headers fail closed.
/// A rebinding page is turned away before anything asks who it is.
pub(crate) fn refusal(peer: &Peer, headers: &HeaderMap) -> Option<Refusal> {
    if !peer.addr.ip().is_loopback() {
        return Some(refuse(Kind::Forbidden, "not_loopback", "Calcifer serves the loopback interface only"));
    }
    let host = match single(headers, header::HOST) {
        Single::Present(host) if own_host(host, peer.local) => host,
        Single::Present(host) => {
            let said = format!("Host {host:?} is not this Calcifer");
            return Some(refuse(Kind::Forbidden, "host_not_allowed", said).remedy("reach it at its own address, as `cozy open` gives it"));
        }
        Single::Absent => {
            return Some(refuse(Kind::Forbidden, "host_not_allowed", "Host None is not this Calcifer").remedy("reach it at its own address, as `cozy open` gives it"));
        }
        Single::Invalid => {
            return Some(refuse(Kind::Forbidden, "host_not_allowed", "Host header is duplicate or invalid").remedy("reach it at its own address, as `cozy open` gives it"));
        }
    };
    match single(headers, header::ORIGIN) {
        Single::Invalid => Some(refuse(Kind::Forbidden, "origin_not_allowed", "Origin header is duplicate or invalid")),
        Single::Present(origin) if origin.strip_prefix("http://") != Some(host) => {
            Some(refuse(Kind::Forbidden, "origin_not_allowed", format!("Origin {origin:?} may not reach Calcifer")))
        }
        Single::Absent if websocket(headers) => {
            Some(refuse(Kind::Forbidden, "origin_not_allowed", "a WebSocket to Calcifer must come from its own page's Origin"))
        }
        Single::Present(_) | Single::Absent => None,
    }
}

/// Verifies that the remote end (`peer`) of an outbound loopback TCP connection whose local end
/// is `local` belongs to Calcifer's own OS account, using the kernel socket table (`tcp_peer_user`).
pub(crate) async fn verify_own_socket_peer(
    peer: SocketAddr,
    local: SocketAddr,
    connected: SystemTime,
) -> Result<(), &'static str> {
    if !peer.ip().is_loopback() || !local.ip().is_loopback() {
        return Err("not_loopback");
    }
    let own = own().ok_or("no_current_user")?;
    let user = lookup(peer, Some(local), connected).await?;
    if &user == own {
        Ok(())
    } else {
        Err("other_account")
    }
}

/// The peer is Calcifer's own OS account, by the kernel's word for its socket: another account on this computer reads nothing
/// through Calcifer, an unlocked encrypted project included. Where the kernel can't say, nothing is let in.
pub(crate) async fn own_user(peer: &Peer) -> Result<(), Refusal> {
    let said = "Calcifer answers only the account it runs as on this computer";
    match (peer.user().await, own()) {
        (Ok(user), Some(own)) if user == own => Ok(()),
        // Which it was, as a code: what the kernel couldn't say of this connection, or that it's another account's.
        (Err(why), _) => Err(Refusal(Error::new(Kind::Forbidden, "other_user", said).cause(format!("peer_{why}")))),
        _ => Err(Refusal(Error::new(Kind::Forbidden, "other_user", said).cause("peer_other_account"))),
    }
}

/// What a browser says of where its request came from (`Sec-Fetch-Site`): no other site's page can say `same-origin`. Another port
/// of this computer is `same-site`, and `none` (a URL typed or opened by another program, or an extension) isn't the page: both
/// refused. Duplicate or non-UTF-8 `Sec-Fetch-Site` headers fail closed. With no `Sec-Fetch-Site`, it's no browser: None. The hot
/// reload socket's exact `Origin` (`refusal`) is a browser's word too, for one that sends no `Sec-Fetch-Site` on an upgrade: a GET
/// of that one path alone.
fn browser(method: &Method, path: &str, headers: &HeaderMap) -> Option<Option<Client>> {
    let hot_reload = *method == Method::GET && path == crate::page::HMR_PATH && websocket(headers);
    match single(headers, "sec-fetch-site") {
        Single::Absent => hot_reload.then_some(Some(Client::Page)),
        Single::Present("same-origin") => Some(Some(Client::Page)),
        Single::Present(_) | Single::Invalid => Some(None),
    }
}

/// `/v1`'s rule: Calcifer's account, then its own page, this computer's cozy with the bearer or, on OpenAI's routes (`openai`) alone, an
/// app with an API key.
pub(crate) async fn admitted(api: &Api, peer: &Peer, method: &Method, path: &str, headers: &HeaderMap, openai: bool) -> Result<Client, Refusal> {
    own_user(peer).await?;
    let (code, said) = match (browser(method, path, headers), bearer(headers)) {
        (Some(None), _) => ("not_own_page", "Calcifer's API answers its own page only: not another site, another port, an extension, or a URL opened directly"),
        (_, Some(token)) if openai && !api.admits(token) => match crate::api_keys::project(api.machines.hubs.home(), token).await {
            Some(project) => return Ok(Client::App { project }),
            None => ("unauthenticated", "this isn't one of Cozy's API keys, or it was revoked: `cozy api-key new <name>` makes one"),
        },
        (_, Some(token)) if !api.admits(token) => ("unauthenticated", "this isn't the bearer in Calcifer's lock record"),
        (Some(Some(client)), _) => return Ok(client),
        (None, Some(_)) => return Ok(Client::Native),
        (None, None) if openai => ("unauthenticated", "this needs one of Cozy's API keys, sent as `Authorization: Bearer <key>`: `cozy api-key new <name>` makes one"),
        (None, None) => ("unauthenticated", "Calcifer answers its own page, and this computer's cozy with the bearer in its lock record"),
    };
    let kind = if code == "unauthenticated" { Kind::Credential } else { Kind::Forbidden };
    let next = if openai && code == "unauthenticated" { "cozy api-key new <name>" } else { "cozy open" };
    Err(Refusal(Error::new(kind, code, said).next(next)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use std::net::{IpAddr, Ipv4Addr};

    fn local_peer(port: u16) -> Peer {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 54321);
        let local = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
        Peer { addr, local: Some(local), accepted: SystemTime::now(), user: Arc::default() }
    }

    #[test]
    fn refusal_rejects_duplicate_and_non_utf8_host_and_origin() {
        let peer = local_peer(4123);

        // Valid single Host + matching Origin passes.
        let mut ok = HeaderMap::new();
        ok.insert(header::HOST, HeaderValue::from_static("127.0.0.1:4123"));
        ok.insert(header::ORIGIN, HeaderValue::from_static("http://127.0.0.1:4123"));
        assert!(refusal(&peer, &ok).is_none());

        // Non-UTF-8 Origin must fail closed, never fail open.
        let mut non_utf8_origin = HeaderMap::new();
        non_utf8_origin.insert(header::HOST, HeaderValue::from_static("127.0.0.1:4123"));
        non_utf8_origin.insert(header::ORIGIN, HeaderValue::from_bytes(b"http://127.0.0.1:4123/\xff").unwrap());
        let refused = refusal(&peer, &non_utf8_origin).expect("non-UTF-8 Origin must be refused");
        assert_eq!(refused.0.code, "origin_not_allowed");

        // Duplicate Origin must fail closed even if the first matches.
        let mut dup_origin = HeaderMap::new();
        dup_origin.insert(header::HOST, HeaderValue::from_static("127.0.0.1:4123"));
        dup_origin.append(header::ORIGIN, HeaderValue::from_static("http://127.0.0.1:4123"));
        dup_origin.append(header::ORIGIN, HeaderValue::from_static("https://evil.example"));
        let refused = refusal(&peer, &dup_origin).expect("duplicate Origin must be refused");
        assert_eq!(refused.0.code, "origin_not_allowed");

        // Duplicate Host must fail closed.
        let mut dup_host = HeaderMap::new();
        dup_host.append(header::HOST, HeaderValue::from_static("127.0.0.1:4123"));
        dup_host.append(header::HOST, HeaderValue::from_static("evil.example"));
        let refused = refusal(&peer, &dup_host).expect("duplicate Host must be refused");
        assert_eq!(refused.0.code, "host_not_allowed");

        // Non-UTF-8 Host must fail closed.
        let mut non_utf8_host = HeaderMap::new();
        non_utf8_host.insert(header::HOST, HeaderValue::from_bytes(b"127.0.0.1:4123\xff").unwrap());
        let refused = refusal(&peer, &non_utf8_host).expect("non-UTF-8 Host must be refused");
        assert_eq!(refused.0.code, "host_not_allowed");
    }

    #[test]
    fn browser_rejects_duplicate_and_non_utf8_sec_fetch_site() {
        let mut ok = HeaderMap::new();
        ok.insert("sec-fetch-site", HeaderValue::from_static("same-origin"));
        assert_eq!(browser(&Method::GET, "/v1/runs", &ok), Some(Some(Client::Page)));

        // Duplicate Sec-Fetch-Site must fail closed (Some(None) -> not_own_page).
        let mut dup = HeaderMap::new();
        dup.append("sec-fetch-site", HeaderValue::from_static("same-origin"));
        dup.append("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert_eq!(browser(&Method::GET, "/v1/runs", &dup), Some(None));

        // Non-UTF-8 Sec-Fetch-Site must fail closed.
        let mut non_utf8 = HeaderMap::new();
        non_utf8.insert("sec-fetch-site", HeaderValue::from_bytes(b"same-origin\xff").unwrap());
        assert_eq!(browser(&Method::GET, "/v1/runs", &non_utf8), Some(None));

        // Absent Sec-Fetch-Site on normal API route is treated as non-browser (requires bearer).
        let empty = HeaderMap::new();
        assert_eq!(browser(&Method::GET, "/v1/runs", &empty), None);
    }
}
