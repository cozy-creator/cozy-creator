//! A rental's own end through its provider, for when the Hub cannot hear its idle release (RunPod
//! `RUNPOD_POD_ID` and `RUNPOD_API_KEY`, vast.ai `CONTAINER_ID` and `CONTAINER_API_KEY`).
//!
//! RunPod's key is account-wide (2026-10-06: a pod's key listed another pod), so the machine keeps
//! it to itself: at boot it removes the key from the files a provider copies the environment into
//! and re-executes itself without it, carrying it on an inherited pipe. Nothing it starts, and no
//! reader of `/proc/<pid>/environ`, sees the key afterwards. Root code that reads this process's
//! memory still could; executors running as another user close that.
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use std::{
    collections::BTreeMap,
    io,
    path::Path,
    sync::Arc,
    time::Duration,
};
#[cfg(target_os = "linux")]
use std::{
    fs::File,
    io::{Read, Write},
};
use tokio_rustls::rustls::{self, pki_types::ServerName, RootCertStore};

const CALL_BUDGET: Duration = Duration::from_secs(30);
/// The fd a re-executed machine reads the credential from: open only when it placed it there.
pub(crate) const CREDENTIAL_FD: i32 = 5;
/// The provider keys a pod's environment carries.
const KEYS: [&str; 2] = ["RUNPOD_API_KEY", "CONTAINER_API_KEY"];
/// Files, under `Grant::system_root`, a provider's tooling may copy the environment into for shells.
const COPIES: &[&str] = &[
    "etc/rp_environment",
    "etc/environment",
    "etc/profile",
    "etc/bash.bashrc",
    "root/.bashrc",
    "root/.profile",
];
const COPY_DIRS: &[&str] = &["etc/profile.d"];

#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum ProviderSelf {
    RunPod {
        pod: String,
        key: String,
        origin: String,
    },
    Vast {
        instance: String,
        key: String,
        origin: String,
    },
}

/// The provider key is never printed.
impl std::fmt::Debug for ProviderSelf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RunPod { pod, origin, .. } => f.debug_struct("RunPod").field("pod", pod).field("origin", origin).finish_non_exhaustive(),
            Self::Vast { instance, origin, .. } => f.debug_struct("Vast").field("instance", instance).field("origin", origin).finish_non_exhaustive(),
        }
    }
}

impl ProviderSelf {
    /// This machine's provider credential, kept by this process alone. With the key still in the
    /// environment (a pod's boot) it scrubs the key's copies under `root` and re-executes this
    /// program without it, and does not return unless that fails; the re-executed machine reads
    /// it from CREDENTIAL_FD. Call before any thread starts.
    pub(crate) fn take(
        root: &Path,
        env: &BTreeMap<String, String>,
        provider_api_origin: Option<&str>,
    ) -> Option<Self> {
        if let Some(own) = inherited() {
            return Some(own);
        }
        let secrets: Vec<&str> = KEYS
            .iter()
            .filter_map(|name| env.get(*name).map(String::as_str))
            .filter(|value| !value.is_empty())
            .collect();
        if secrets.is_empty() {
            return None;
        }
        let own = Self::from_env(env, provider_api_origin);
        for copy in copies(root) {
            match scrub(&copy, &secrets) {
                Ok(true) => tracing::info!(
                    "removed the provider key from {}",
                    copy.display()
                ),
                Ok(false) => (),
                Err(error) => tracing::warn!(
                    "cannot remove the provider key from {}: {error}",
                    copy.display()
                ),
            }
        }
        let error = reexec(own.as_ref());
        tracing::warn!("cannot restart without the provider key in the environment ({error}); children still never inherit it");
        for name in KEYS {
            std::env::remove_var(name);
        }
        own
    }

    /// The pod's own provider credential, when its provider gave one.
    /// `provider_api_origin` comes only from dev-gated loopback `machine.provider_api_origin`.
    pub(crate) fn from_env(
        env: &BTreeMap<String, String>,
        provider_api_origin: Option<&str>,
    ) -> Option<Self> {
        let get = |name: &str| env.get(name).filter(|v| !v.is_empty()).cloned();
        let origin = |default: &str| {
            provider_api_origin
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| default.to_owned())
        };
        if let (Some(pod), Some(key)) = (get("RUNPOD_POD_ID"), get("RUNPOD_API_KEY")) {
            return Some(Self::RunPod {
                pod,
                key,
                origin: origin("https://api.runpod.io"),
            });
        }
        if let (Some(instance), Some(key)) = (get("CONTAINER_ID"), get("CONTAINER_API_KEY")) {
            return Some(Self::Vast {
                instance,
                key,
                origin: origin("https://console.vast.ai"),
            });
        }
        None
    }

    /// Ends this pod at its provider and asks again until the provider has taken it: this process ends with the pod, so it never
    /// returns (cl-977: one refused or lost call left a released pod billing). A refused or unanswered end is asked again 2 s later,
    /// doubling to a minute; an accepted one that hasn't taken the pod yet, a minute later, doubling to ten.
    pub(crate) async fn end_until_gone(&self) -> ! {
        const MOST_REFUSED: Duration = Duration::from_secs(60);
        const MOST_ACCEPTED: Duration = Duration::from_secs(600);
        let (mut refused, mut accepted) = (Duration::from_secs(2), Duration::from_secs(60));
        let mut asks = 0u32;
        loop {
            asks += 1;
            let wait = match self.end().await {
                Ok(()) => {
                    tracing::info!(target: crate::config::MACHINE, "the provider accepted this pod's end (ask {asks}); asked again in {} s if the pod is still here", accepted.as_secs());
                    let next = (accepted * 2).min(MOST_ACCEPTED);
                    std::mem::replace(&mut accepted, next)
                }
                Err(error) => {
                    tracing::error!(target: crate::config::MACHINE, "the provider did not end this pod (ask {asks}: {error}); asking again in {} s", refused.as_secs());
                    let next = (refused * 2).min(MOST_REFUSED);
                    std::mem::replace(&mut refused, next)
                }
            };
            tokio::time::sleep(wait).await;
        }
    }

    /// Ends this pod at its provider, so billing stops.
    pub(crate) async fn end(&self) -> io::Result<()> {
        self.ask(false).await
    }

    /// Stops this pod at its provider, as its provider stops one itself (vast's balance stop of hougetsu, 11-17): a dev
    /// machine's test of how its Hub closes a stopped rental (`stop_when_asked`, cl-1203). Its own instance only.
    pub(crate) async fn stop(&self) -> io::Result<()> {
        self.ask(true).await
    }

    /// Ends this pod at its provider, or (`stop`) stops it.
    async fn ask(&self, stop: bool) -> io::Result<()> {
        let (origin, method, path, key, body) = match self {
            Self::RunPod { pod, key, origin } if stop => {
                let query = format!("mutation {{ podStop(input: {{podId: {pod:?}}}) {{ id }} }}");
                let body = serde_json::to_vec(&serde_json::json!({ "query": query }))?;
                (origin, Method::POST, "/graphql".to_owned(), key, body)
            }
            Self::Vast { instance, key, origin } if stop => {
                let body = serde_json::to_vec(&serde_json::json!({ "state": "stopped" }))?;
                (origin, Method::PUT, format!("/api/v0/instances/{instance}/"), key, body)
            }
            Self::RunPod { pod, key, origin } => {
                let query = format!("mutation {{ podTerminate(input: {{podId: {pod:?}}}) }}");
                let body = serde_json::to_vec(&serde_json::json!({ "query": query }))?;
                (origin, Method::POST, "/graphql".to_owned(), key, body)
            }
            Self::Vast {
                instance,
                key,
                origin,
            } => (
                origin,
                Method::DELETE,
                format!("/api/v0/instances/{instance}/"),
                key,
                vec![],
            ),
        };
        let (status, answer) =
            tokio::time::timeout(CALL_BUDGET, call(origin, method, &path, key, body))
                .await
                .map_err(|_| {
                    io::Error::other("the provider did not answer within its call budget")
                })??;
        // RunPod answers GraphQL errors with HTTP 200 and an `errors` list.
        let refused = serde_json::from_slice::<serde_json::Value>(&answer)
            .ok()
            .and_then(|v| v.get("errors").cloned())
            .filter(|e| !e.is_null());
        match (status.is_success(), refused) {
            (true, None) => Ok(()),
            (_, Some(errors)) => Err(io::Error::other(format!(
                "the provider refused: {errors:.512}"
            ))),
            (false, None) => Err(io::Error::other(format!(
                "the provider answered HTTP {status}"
            ))),
        }
    }
}

/// A dev machine's own stop at its provider (`dev = true` in its config.toml when asked, else nothing): root on the pod sends
/// its service SIGUSR2, and the release-gate cell `rental-stop-closes` (cl-1203, th-404) watches its Hub close and destroy it.
/// Nothing but this process holds the key, and it stops nothing but this pod.
#[cfg(unix)]
pub(crate) async fn stop_when_asked(own: ProviderSelf) {
    use tokio::signal::unix::{signal, SignalKind};
    let Ok(mut asked) = signal(SignalKind::user_defined2()) else { return };
    while asked.recv().await.is_some() {
        if !api::config::load_rental(None).is_ok_and(|loaded| loaded.config.dev) {
            tracing::warn!(target: crate::config::MACHINE, "asked to stop at its provider, but this is no dev machine (`dev = true`): nothing done");
            continue;
        }
        match own.stop().await {
            Ok(()) => tracing::warn!(target: crate::config::MACHINE, "dev: stopped at its provider, as asked"),
            Err(error) => tracing::warn!(target: crate::config::MACHINE, "dev: its provider did not stop it: {error}"),
        }
    }
}

/// A provider credential is a Linux pod's: elsewhere nothing is handed on or re-executed.
#[cfg(not(target_os = "linux"))]
fn reexec(_own: Option<&ProviderSelf>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, "a provider credential is a Linux pod's")
}

#[cfg(not(target_os = "linux"))]
fn inherited() -> Option<ProviderSelf> {
    None
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn hand_on(_own: &ProviderSelf) -> bool {
    false
}

/// Runs this program again in this process with the same arguments, the provider keys dropped
/// from its environment and the credential on CREDENTIAL_FD. Returns only on failure.
#[cfg(target_os = "linux")]
fn reexec(own: Option<&ProviderSelf>) -> io::Error {
    use std::os::unix::process::CommandExt;
    if own.is_some_and(|own| !hand_on(own)) {
        return io::Error::other("cannot place the credential");
    }
    let mut args = std::env::args_os();
    let mut command = std::process::Command::new("/proc/self/exe");
    if let Some(name) = args.next() {
        command.arg0(name);
    }
    command.args(args);
    for name in KEYS {
        command.env_remove(name);
    }
    command.exec()
}

/// The credential a parent handed this process on CREDENTIAL_FD, read once (the fd is then
/// closed); None when it handed none.
#[cfg(target_os = "linux")]
fn inherited() -> Option<ProviderSelf> {
    use rustix::fs::{fcntl_setfl, OFlags};
    // The parent's pipe, written and closed before the exec; nonblocking, so whatever else
    // sits there never makes a read wait.
    let pipe = platform::process::take_handed(CREDENTIAL_FD)?;
    fcntl_setfl(&pipe, OFlags::NONBLOCK).ok()?;
    let mut bytes = Vec::new();
    let _ = pipe.take(64 << 10).read_to_end(&mut bytes);
    serde_json::from_slice(&bytes).ok()
}

/// Places the credential on CREDENTIAL_FD for the program this process execs next. It fits a
/// pipe's buffer: written and closed before the exec.
#[cfg(target_os = "linux")]
pub(crate) fn hand_on(own: &ProviderSelf) -> bool {
    super::supervise::cloexec_pipe()
        .and_then(|(read, write)| {
            File::from(write).write_all(&serde_json::to_vec(own)?)?;
            Ok(super::supervise::inherit(read, CREDENTIAL_FD))
        })
        .unwrap_or(false)
}

fn copies(root: &Path) -> Vec<std::path::PathBuf> {
    let mut found: Vec<_> = COPIES.iter().map(|copy| root.join(copy)).collect();
    for dir in COPY_DIRS {
        if let Ok(entries) = std::fs::read_dir(root.join(dir)) {
            found.extend(entries.flatten().map(|entry| entry.path()));
        }
    }
    found
}

/// Drops every line of `path` that names a provider key or holds one of `secrets`; true when it
/// removed any. The file keeps its mode, and is replaced in one rename.
fn scrub(path: &Path, secrets: &[&str]) -> io::Result<bool> {
    let text = match std::fs::read(path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) if error.kind() == io::ErrorKind::IsADirectory => return Ok(false),
        Err(error) => return Err(error),
    };
    let names: Vec<String> = KEYS.iter().map(|name| format!("{name}=")).collect();
    let holds = |line: &[u8], needle: &[u8]| line.windows(needle.len()).any(|w| w == needle);
    let kept: Vec<&[u8]> = text
        .split_inclusive(|b| *b == b'\n')
        .filter(|line| {
            !secrets.iter().any(|secret| holds(line, secret.as_bytes()))
                && !names.iter().any(|name| holds(line, name.as_bytes()))
        })
        .collect();
    if kept.iter().map(|line| line.len()).sum::<usize>() == text.len() {
        return Ok(false);
    }
    let mode = std::fs::metadata(path)?.permissions();
    let staged = path.with_file_name(format!(
        ".{}.cozy-scrub",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    std::fs::write(&staged, kept.concat())?;
    std::fs::set_permissions(&staged, mode)?;
    std::fs::rename(&staged, path)?;
    Ok(true)
}

async fn call(
    origin: &str,
    method: Method,
    path: &str,
    key: &str,
    body: Vec<u8>,
) -> io::Result<(StatusCode, Bytes)> {
    let (tls, authority) = match (
        origin.strip_prefix("https://"),
        origin.strip_prefix("http://"),
    ) {
        (Some(authority), _) => (true, authority),
        (None, Some(authority)) if authority.starts_with("127.0.0.1:") => (false, authority),
        _ => {
            return Err(io::Error::other(
                "machine.provider_api_origin must be https, or http on 127.0.0.1",
            ))
        }
    };
    let (host, port) = match authority
        .rsplit_once(':')
        .map(|(h, p)| (h, p.parse::<u16>()))
    {
        Some((host, Ok(port))) => (host.to_owned(), port),
        _ => (authority.to_owned(), 443),
    };
    let tcp = super::net::connect(&host, port).await?;
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("host", &host)
        .header("authorization", format!("Bearer {key}"))
        .header("content-type", "application/json")
        .header("user-agent", "engine")
        .body(Full::new(Bytes::from(body)))
        .map_err(io::Error::other)?;
    let response = if tls {
        let roots = RootCertStore {
            roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
        };
        let config = rustls::ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(io::Error::other)?
        .with_root_certificates(roots)
        .with_no_client_auth();
        let name = ServerName::try_from(host.clone()).map_err(io::Error::other)?;
        let stream = tokio_rustls::TlsConnector::from(Arc::new(config))
            .connect(name, tcp)
            .await?;
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .map_err(io::Error::other)?;
        tokio::spawn(connection);
        sender
            .send_request(request)
            .await
            .map_err(io::Error::other)?
    } else {
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(tcp))
            .await
            .map_err(io::Error::other)?;
        tokio::spawn(connection);
        sender
            .send_request(request)
            .await
            .map_err(io::Error::other)?
    };
    let status = response.status();
    let answer = Limited::new(response.into_body(), 64 << 10)
        .collect()
        .await
        .map_err(io::Error::other)?
        .to_bytes();
    Ok((status, answer))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::PermissionsExt as _};

    #[test]
    fn a_provider_s_lines_go_from_its_files_and_the_rest_stays() {
        let dir = tempfile::tempdir().unwrap();
        let (one, two) = (dir.path().join("etc/environment"), dir.path().join("etc/profile.d/pod.sh"));
        fs::create_dir_all(two.parent().unwrap()).unwrap();
        fs::write(&one, format!("LANG=C\n{}=k-123\nTZ=UTC\n", KEYS[0])).unwrap();
        fs::write(&two, "export OTHER=k-123\nexport A=1\n").unwrap();
        fs::set_permissions(&one, fs::Permissions::from_mode(0o640)).unwrap();
        let changed: Vec<_> = copies(dir.path()).into_iter().filter(|file| scrub(file, &["k-123"]).unwrap()).collect();
        assert_eq!(changed, [one.clone(), two.clone()]);
        assert_eq!(fs::read_to_string(&one).unwrap(), "LANG=C\nTZ=UTC\n");
        assert_eq!(fs::read_to_string(&two).unwrap(), "export A=1\n");
        assert_eq!(fs::metadata(&one).unwrap().permissions().mode() & 0o777, 0o640);
    }
}
