//! What an evaluation asks of the running Calcifer: where it is, and a project of its own whose boxes Calcifer's rewriter rewrites.

use std::collections::BTreeMap;
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use api::calcifer::{
    Holder, PROCESS_HEADER,
    project::{AssetVersions, Import, NewAsset, Open, Opened},
};
use platform::{
    lock::{Kind, LockFile},
    process::{Birth, State},
};
use reqwest::{Method, RequestBuilder, StatusCode};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::metrics::vlm_judge::truncate_chars;
use crate::{EvalError, Result};

/// Runs `fut` to its end, on a thread of its own inside a Tokio runtime.
pub(crate) fn run_async<F, T>(fut: F) -> Result<T>
where
    F: Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    let exec = || -> Result<T> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| EvalError::Runner(format!("tokio runtime init failed: {e}")))?;
        rt.block_on(fut)
    };
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::spawn(exec)
            .join()
            .map_err(|_| EvalError::Runner("async worker thread panicked".into()))?
    } else {
        exec()
    }
}

/// The Calcifer running on this computer, if one is.
pub(crate) fn discover_calcifer_holder() -> Option<Holder> {
    let path: PathBuf = api::config::load().ok()?.home.calcifer_lock();
    if !path.exists() {
        return None;
    }
    let lock = LockFile::new(&path);
    if matches!(lock.try_lock(Kind::Shared), Ok(Some(_))) {
        return None;
    }
    let holder: Holder = serde_json::from_slice(&lock.holder().ok()??).ok()?;
    let alive = Birth::of(holder.pid).and_then(|birth| birth.state()).is_ok_and(|state| state != State::Gone);
    alive.then_some(holder)
}

fn percent_encode_path_segment(raw: &str) -> String {
    use std::fmt::Write as _;
    raw.bytes().fold(String::with_capacity(raw.len()), |mut out, b| {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
        out
    })
}

/// A project write Calcifer keeps its answer to; it refuses some without a key.
fn keyed(asked: RequestBuilder) -> RequestBuilder {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    asked.header("idempotency-key", format!("cozy-eval-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)))
}

/// Requests to one Calcifer.
struct Asking {
    http: reqwest::Client,
    token: Option<String>,
}

impl Asking {
    fn new(token: Option<String>, timeout: Duration) -> Result<Self> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(timeout)
            .build()
            .map_err(|e| EvalError::Runner(format!("Calcifer HTTP client init failed: {e}")))?;
        Ok(Self { http, token })
    }

    /// The answer's body, or None where what it asks of isn't there.
    async fn find(&self, method: Method, url: &str, with: impl FnOnce(RequestBuilder) -> RequestBuilder) -> Result<Option<String>> {
        match self.send(method, url, with).await? {
            Err((StatusCode::NOT_FOUND, _)) => Ok(None),
            answer => answer.map(Some).map_err(|(_, refused)| refused),
        }
    }

    async fn ask(&self, method: Method, url: &str, with: impl FnOnce(RequestBuilder) -> RequestBuilder) -> Result<String> {
        self.send(method, url, with).await?.map_err(|(_, refused)| refused)
    }

    async fn send(&self, method: Method, url: &str, with: impl FnOnce(RequestBuilder) -> RequestBuilder) -> Result<std::result::Result<String, (StatusCode, EvalError)>> {
        let what = format!("Calcifer {method} {url}");
        let mut asked = with(self.http.request(method, url)).header(PROCESS_HEADER, std::process::id().to_string());
        if let Some(token) = &self.token {
            asked = asked.bearer_auth(token);
        }
        let answer = asked.send().await.map_err(|e| EvalError::Runner(format!("{what} failed: {e}")))?;
        let status = answer.status();
        let body = answer.text().await.unwrap_or_default();
        if status.is_success() {
            return Ok(Ok(body));
        }
        let said = serde_json::from_str::<Value>(&body).ok().and_then(|said| said.get("message")?.as_str().map(str::to_owned));
        let refused = format!("{what} returned {status}: {}", said.unwrap_or_else(|| truncate_chars(body.trim(), 300)));
        Ok(Err((status, EvalError::Runner(refused))))
    }
}

/// A rewrite as Calcifer's own rewriter makes it for a render of a box with these fields.
#[derive(Debug)]
pub(crate) struct BoxRewrite {
    pub(crate) prompt: String,
    pub(crate) rewriter_label: Option<String>,
    pub(crate) latency: Duration,
}

/// A project of a running Calcifer.
#[derive(Debug, Clone)]
pub(crate) struct CalciferProject {
    url: String,
    id: String,
    token: Option<String>,
    timeout: Duration,
}

impl CalciferProject {
    /// Opens `folder` as a new unencrypted project of the Calcifer at `url`.
    pub(crate) fn open(url: &str, token: Option<&str>, folder: PathBuf, timeout: Duration) -> Result<Self> {
        let url = url.trim().trim_end_matches('/').to_owned();
        let token = token.map(str::trim).filter(|token| !token.is_empty()).map(str::to_owned);
        let (asking, projects) = (Asking::new(token.clone(), timeout)?, format!("{url}/v1/projects"));
        let id = run_async(async move {
            let open = Open { path: folder, starter: false, unencrypted: true, passphrase: None };
            let opened = asking.ask(Method::POST, &projects, |asked| asked.json(&open)).await?;
            let opened: Opened = serde_json::from_str(&opened).map_err(|e| EvalError::Runner(format!("invalid Calcifer Opened JSON: {e}")))?;
            Ok(opened.id)
        })?;
        Ok(Self { url, id, token, timeout })
    }

    fn at(&self, rest: &str) -> String {
        format!("{}/v1/projects/{}/{rest}", self.url, percent_encode_path_segment(&self.id))
    }

    /// Makes the box `name` with `tool` and `fields` (in place of one an earlier try left) and has its prompt rewritten by `mode` on
    /// `machine` (none: Calcifer picks). The caller deletes it, also after an error.
    pub(crate) fn rewrite_in_box(&self, name: &str, tool: &str, fields: Map<String, Value>, mode: &str, machine: Option<&str>) -> Result<BoxRewrite> {
        self.delete(name)?;
        let new_box = NewAsset {
            tool: tool.to_owned(),
            at: None,
            name: Some(name.to_owned()),
            fields,
            exact: true,
            kind: None,
            reads: None,
            moves: BTreeMap::new(),
            placed: BTreeMap::new(),
        };
        let mode = json!({"mode": mode, "on": machine.map(str::trim).filter(|name| !name.is_empty()).as_slice()});
        let (assets, enhance) = (self.at("assets"), self.at(&format!("assets/{}/enhance", percent_encode_path_segment(name))));
        let asking = Asking::new(self.token.clone(), self.timeout)?;
        let (said, latency) = run_async(async move {
            asking.ask(Method::POST, &assets, |asked| keyed(asked).json(&new_box)).await?;
            let t0 = Instant::now();
            let said = asking.ask(Method::POST, &enhance, |asked| asked.json(&mode)).await?;
            Ok((said, t0.elapsed()))
        })?;
        let said: Value = serde_json::from_str(&said).map_err(|e| EvalError::Runner(format!("invalid Calcifer rewrite JSON: {e}")))?;
        let text = |field: &str| said.get(field).and_then(Value::as_str).map(str::trim).filter(|text| !text.is_empty()).map(str::to_owned);
        match (text("status").as_deref(), text("prompt")) {
            (Some("enhanced" | "cached"), Some(prompt)) => Ok(BoxRewrite { prompt, rewriter_label: text("rewriter_label"), latency }),
            (status, _) => Err(EvalError::Runner(format!(
                "Calcifer rewrote nothing ({}): {}",
                status.unwrap_or("no status"),
                text("note").unwrap_or_default()
            ))),
        }
    }

    /// Puts the picture at `path` into the project as the box `name`, unless that already holds it.
    pub(crate) fn stage_picture(&self, name: &str, path: &Path) -> Result<()> {
        let bytes = fs::read(path).map_err(|e| EvalError::Manifest(format!("failed to read reference image {}: {e}", path.display())))?;
        let sha256 = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
        let (asset, imports) = (self.at(&format!("assets/{}", percent_encode_path_segment(name))), self.at("imports"));
        let (file, project) = (format!("{}/v1/project-files/{sha256}", self.url), self.id.clone());
        let import = Import {
            source: sha256.clone(),
            name: Some(name.to_owned()),
            at: None,
            description: None,
            exact: true,
            moves: BTreeMap::new(),
            placed: BTreeMap::new(),
        };
        let asking = Asking::new(self.token.clone(), self.timeout)?;
        run_async(async move {
            let held = asking.find(Method::GET, &asset, |asked| asked).await?.and_then(|held| serde_json::from_str::<AssetVersions>(&held).ok());
            if held.is_some_and(|held| held.asset.sha256.as_deref() == Some(sha256.as_str()) && !held.asset.absent) {
                return Ok(());
            }
            asking
                .ask(Method::PUT, &file, |asked| {
                    asked.query(&[("project", project)]).header(reqwest::header::CONTENT_TYPE, "application/octet-stream").body(bytes)
                })
                .await?;
            asking.find(Method::DELETE, &asset, keyed).await?;
            asking.ask(Method::POST, &imports, |asked| keyed(asked).json(&import)).await?;
            Ok(())
        })
    }

    /// Deletes the box `name`, if there is one.
    pub(crate) fn delete(&self, name: &str) -> Result<()> {
        let asset = self.at(&format!("assets/{}", percent_encode_path_segment(name)));
        let asking = Asking::new(self.token.clone(), self.timeout)?;
        run_async(async move { asking.find(Method::DELETE, &asset, keyed).await.map(|_| ()) })
    }
}
