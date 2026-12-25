//! Sources: parse, pin, list and select their members, and download remote ones.
//!
//! `hf://<org>/<repo>[@<revision>][/<path>]`, `civitai://<version>[/<file id>]`, a
//! huggingface.co, civitai.com or civitai.red URL, any other https URL (one file), or a local file or
//! directory. A revision pins to its full commit; members carry the provider's sha256.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use base64::{engine::general_purpose::STANDARD, Engine};

use serde::Deserialize;

use crate::err::{refuse, Code, Refusal, Result};
use crate::fetch::ask;
use crate::fetch::policy::{base_host, SourcePolicy};
use crate::fetch::{Client, GetError};

/// The most bytes of one listing or document read whole.
const DOCUMENT_BYTES: usize = 32 << 20;

/// Provider origins and credentials (`bearer <token>` or empty), each presented only to
/// its own host. A loopback test origin is reached only as a declared local origin.
#[derive(Clone)]
pub struct Access {
    pub huggingface: String,
    pub civitai: String,
    pub huggingface_token: String,
    pub civitai_token: String,
    pub token: Option<Arc<dyn crate::fetch::TokenProvider>>,
    /// The async caller's runtime, driven from its blocking import worker. None keeps the
    /// existing synchronous CLI/Python path.
    pub runtime: Option<tokio::runtime::Handle>,
    /// Owned by the async frontend's drop/callback guard.
    pub cancelled: Option<Arc<AtomicBool>>,
    /// Wakes a worker driven by a caller Handle even after a current-thread caller stops
    /// driving I/O. The owned cancel guard sets `cancelled` before notifying waiters.
    pub cancel_notify: Option<Arc<tokio::sync::Notify>>,
    /// Extra source trust roots supplied by the caller, in DER.
    pub ca_der: Option<Vec<u8>>,
}

impl std::fmt::Debug for Access {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Access")
            .field("huggingface", &self.huggingface)
            .field("civitai", &self.civitai)
            .finish_non_exhaustive()
    }
}

impl Default for Access {
    fn default() -> Access {
        Access {
            huggingface: "https://huggingface.co".into(),
            civitai: "https://civitai.com".into(),
            huggingface_token: String::new(),
            civitai_token: String::new(),
            token: None,
            runtime: None,
            cancelled: None,
            cancel_notify: None,
            ca_der: None,
        }
    }
}

impl Access {
    /// Empty default credentials (TensorFS library never reads tokens implicitly from env, `cl-1379`).
    pub fn from_env() -> Access {
        Access::default()
    }
}

/// A parsed source: a Hugging Face repo or dataset path, a Civitai version, a plain URL or a local path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Spec {
    Hf {
        org: String,
        repo: String,
        revision: String,
        path: String,
    },
    HfDataset {
        org: String,
        repo: String,
        revision: String,
        path: String,
    },
    Civitai {
        version: u64,
        file: Option<u64>,
    },
    Url(String),
    Local(PathBuf),
}

/// The host a remote member is fetched from, which picks its base URL and credentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Hf,
    Civitai,
    Web,
}

/// One file a source may select: its path, where it is, and its length and sha256 when known.
#[derive(Debug, Clone)]
pub struct Member {
    /// Path in the source tree.
    pub path: String,
    pub at: At,
    pub length: Option<u64>,
    pub sha256: Option<String>,
}

/// Where a member is: a local file, or a URL at a provider.
#[derive(Debug, Clone)]
pub enum At {
    Local(PathBuf),
    Remote { url: String, provider: Provider },
}

fn not<T>(why: impl Into<String>) -> Result<T> {
    refuse(Code::SOURCE_NOT_ALLOWED, why)
}

fn hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Splits `<revision_head>` + optional `<tail>` so Hugging Face refs with slashes
/// (`refs/convert/parquet`, `refs/pr/1`, `refs/heads/main`) stay intact as the revision while any
/// remaining segments become the repo-relative path.
fn split_hf_revision_and_path(rev_head: &str, tail: &str) -> Result<(String, String)> {
    if rev_head == "refs" {
        let mut rest = tail.split('/').filter(|s| !s.is_empty());
        let (Some(kind), Some(name)) = (rest.next(), rest.next()) else {
            return not(format!("incomplete Hugging Face ref revision `refs/{tail}`"));
        };
        let path = rest.collect::<Vec<_>>().join("/");
        return Ok((format!("refs/{kind}/{name}"), path));
    }
    Ok((rev_head.to_string(), tail.trim_matches('/').to_string()))
}

/// Parses `hf://`, `hf://datasets/`, `civitai://`, a URL or a local path into a `Spec`.
pub fn parse(raw: &str) -> Result<Spec> {
    let raw = raw.trim();
    if let Some(rest) = raw.strip_prefix("hf://") {
        if let Some(ds_rest) = rest.strip_prefix("datasets/") {
            let mut parts = ds_rest.splitn(3, '/');
            let (Some(org), Some(named)) = (parts.next(), parts.next()) else {
                return not(format!("{raw}: hf://datasets/<org>/<repo>[@<revision>][/<path>]"));
            };
            let tail = parts.next().unwrap_or("");
            let (repo, revision, path) = match named.split_once('@') {
                Some((repo, rev_head)) => {
                    if rev_head.is_empty() {
                        return not(format!("{raw}: hf://datasets/<org>/<repo>[@<revision>][/<path>]"));
                    }
                    let (revision, path) = split_hf_revision_and_path(rev_head, tail)?;
                    (repo, revision, path)
                }
                None => (named, "main".to_string(), tail.trim_matches('/').to_string()),
            };
            if org.is_empty() || repo.is_empty() || revision.is_empty() {
                return not(format!("{raw}: hf://datasets/<org>/<repo>[@<revision>][/<path>]"));
            }
            return Ok(Spec::HfDataset {
                org: org.into(),
                repo: repo.into(),
                revision,
                path,
            });
        }
        let mut parts = rest.splitn(3, '/');
        let (Some(org), Some(named)) = (parts.next(), parts.next()) else {
            return not(format!("{raw}: hf://<org>/<repo>[@<revision>][/<path>]"));
        };
        let (repo, revision) = named.split_once('@').unwrap_or((named, "main"));
        let path = parts.next().unwrap_or("").trim_matches('/').to_string();
        return Ok(Spec::Hf {
            org: org.into(),
            repo: repo.into(),
            revision: revision.into(),
            path,
        });
    }
    if let Some(rest) = raw.strip_prefix("civitai://") {
        let (version, file) = rest.split_once('/').unwrap_or((rest, ""));
        let number = |s: &str| {
            s.parse::<u64>().map_err(|_| Refusal {
                code: Code::SOURCE_NOT_ALLOWED,
                detail: format!("{raw}: civitai://<version>[/<file id>]"),
            })
        };
        let file = if file.is_empty() {
            None
        } else {
            Some(number(file)?)
        };
        return Ok(Spec::Civitai {
            version: number(version)?,
            file,
        });
    }
    let Some(rest) = raw
        .strip_prefix("https://")
        .or_else(|| raw.strip_prefix("http://"))
    else {
        return Ok(Spec::Local(PathBuf::from(raw)));
    };
    let (host, rest) = rest.split_once('/').unwrap_or((rest, ""));
    let (without_frag, _) = rest.split_once('#').unwrap_or((rest, ""));
    let (path, query) = without_frag.split_once('?').unwrap_or((without_frag, ""));
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    match host.to_ascii_lowercase().as_str() {
        "huggingface.co" | "hf.co" => match parts.as_slice() {
            ["datasets", org, repo] => Ok(Spec::HfDataset {
                org: (*org).into(),
                repo: (*repo).into(),
                revision: "main".into(),
                path: String::new(),
            }),
            ["datasets", org, repo, "tree" | "blob" | "resolve", rev_head, tail @ ..] => {
                let (revision, path) = split_hf_revision_and_path(rev_head, &tail.join("/"))?;
                Ok(Spec::HfDataset {
                    org: (*org).into(),
                    repo: (*repo).into(),
                    revision,
                    path,
                })
            }
            [org, repo] => Ok(Spec::Hf {
                org: (*org).into(),
                repo: (*repo).into(),
                revision: "main".into(),
                path: String::new(),
            }),
            [org, repo, "tree" | "blob" | "resolve", rev_head, tail @ ..] => {
                let (revision, path) = split_hf_revision_and_path(rev_head, &tail.join("/"))?;
                Ok(Spec::Hf {
                    org: (*org).into(),
                    repo: (*repo).into(),
                    revision,
                    path,
                })
            }
            _ => not(format!(
                "{}: a Hugging Face URL names a repository, a tree or a file",
                crate::fetch::shown(raw)
            )),
        },
        // civitai.red serves the same versions (mature ones too) through civitai.com's API.
        "civitai.com" | "www.civitai.com" | "civitai.red" | "www.civitai.red" => {
            let version = query
                .split('&')
                .find_map(|q| q.strip_prefix("modelVersionId="));
            match (parts.as_slice(), version) {
                (["api", "download", "models", v], _) => parse(&format!("civitai://{v}")),
                (["models", ..], Some(v)) => parse(&format!("civitai://{v}")),
                _ => not(format!("{}: a Civitai URL names one model version", crate::fetch::shown(raw))),
            }
        }
        _ => Ok(Spec::Url(raw.to_string())),
    }
}

impl Access {
    fn base(&self, p: Provider) -> &str {
        match p {
            Provider::Hf => self.huggingface.trim_end_matches('/'),
            Provider::Civitai => self.civitai.trim_end_matches('/'),
            Provider::Web => "",
        }
    }

    fn policy(&self, p: Provider) -> SourcePolicy {
        let mut hosts: Vec<String> = match p {
            Provider::Hf => vec!["huggingface.co".into(), ".huggingface.co".into(), "hf.co".into(), ".hf.co".into()],
            Provider::Civitai => vec![
                "civitai.com".into(),
                ".civitai.com".into(),
                "civitai-delivery-worker-prod.5ac0637cfd0766c97916cefa3764fbdf.r2.cloudflarestorage.com".into(),
            ],
            Provider::Web => vec![],
        };
        if let Ok(host) = base_host(self.base(p)) {
            hosts.push(host);
        }
        SourcePolicy {
            any_host: p == Provider::Web,
            allowed_hosts: hosts,
            max_redirects: 5,
            ..Default::default()
        }
    }

    /// The provider's credential, presented only to its own host (a redirect elsewhere drops it).
    fn headers(&self, p: Provider, url: &str) -> Vec<(String, String)> {
        let token = match p {
            Provider::Hf => &self.huggingface_token,
            Provider::Civitai => &self.civitai_token,
            Provider::Web => return vec![],
        };
        let token = token.strip_prefix("bearer ").unwrap_or(token).trim();
        let ours =
            base_host(self.base(p)).is_ok_and(|host| base_host(url).is_ok_and(|at| at == host));
        match token.is_empty() || !ours {
            true => vec![],
            false => vec![("authorization".into(), format!("Bearer {token}"))],
        }
    }
}

pub struct Scope<'a> {
    access: &'a Access,
    stop: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl std::ops::Deref for Scope<'_> {
    type Target = Access;
    fn deref(&self) -> &Access {
        self.access
    }
}

impl<'a> Scope<'a> {
    pub fn new(access: &'a Access, stop: Option<&'a (dyn Fn() -> bool + Sync)>) -> Self {
        Self { access, stop }
    }

    pub fn check(&self) -> Result<()> {
        if self
            .cancelled
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
            || self.stop.is_some_and(|stop| stop())
        {
            return refuse(Code::TRANSFER_FAILED, "the import was stopped");
        }
        Ok(())
    }

    async fn until<T>(&self, work: impl std::future::Future<Output = Result<T>>) -> Result<T> {
        let mut work = std::pin::pin!(work);
        let idle = tokio::sync::Notify::new();
        let notify = self.cancel_notify.as_deref().unwrap_or(&idle);
        // A caller's `stop` has no wake of its own: it's asked this often. `cancelled` with `cancel_notify` wakes the wait.
        let asked = self.stop.is_some();
        loop {
            let wake = notify.notified();
            let mut wake = std::pin::pin!(wake);
            // Register before checking the flag: cancel can race the next work poll, and
            // notify_waiters must wake Handle::block_on without the runtime I/O driver.
            let _ = wake.as_mut().enable();
            self.check()?;
            tokio::select! {
                biased;
                _ = &mut wake => {},
                answer = &mut work => { self.check()?; return answer; },
                _ = tokio::time::sleep(Duration::from_millis(25)), if asked => {},
            }
        }
    }

    pub fn list(&self, spec: &Spec) -> Result<Listing> {
        list_in(spec, self)
    }
    pub fn land(&self, member: &Member, dest: &Path, landed: &mut (dyn FnMut(u64) + Send)) -> Result<PathBuf> {
        land_in(member, dest, self, landed)
    }
    pub fn read_small(&self, member: &Member) -> Result<Vec<u8>> {
        read_small_in(member, self)
    }

    /// GET `url` from `p` (bytes `range` when given: from, and through) into `sink`, which takes
    /// each body frame with the byte it starts at ([`ask::get`]); the `Link: rel="next"` page
    /// when the answer names one.
    fn get(
        &self,
        p: Provider,
        url: &str,
        range: Option<(u64, Option<u64>)>,
        sink: &mut ask::Sink<'_>,
    ) -> Result<Option<String>> {
        let headers = self.headers(p, url);
        self.check()?;
        let client = match self.ca_der.as_deref() {
            Some(der) => Client::with_roots(
                self.policy(p),
                format!(
                    "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
                    STANDARD.encode(der)
                )
                .as_bytes(),
            )?,
            None => Client::new(self.policy(p)),
        };
        let work = self.until(async {
            let mut sink = |at, frame: &[u8]| {
                self.check()?;
                sink(at, frame)
            };
            let got = ask::get(&client, url, &headers, self.token.as_deref(), range, &mut sink).await;
            let what = |status| format!("{}: HTTP {status}", crate::fetch::shown(url));
            match got.map_err(GetError::refusal)? {
                Ok(headers) => Ok(headers.get("link").and_then(|v| v.to_str().ok()).and_then(next_link)),
                Err(status @ (404 | 410)) => refuse(Code::REF_NOT_FOUND, what(status)),
                Err(status @ (401 | 403)) => refuse(Code::PERMISSION_DENIED, what(status)),
                Err(status) => refuse(Code::ORIGIN_REFUSED, what(status)),
            }
        });
        match &self.runtime {
            Some(runtime) => runtime.block_on(work),
            None => crate::fetch::runtime()?.block_on(work),
        }
    }

    fn get_json<T: for<'d> Deserialize<'d>>(
        &self,
        p: Provider,
        url: &str,
    ) -> Result<(T, Option<String>)> {
        let body = self.document(p, url)?;
        let doc = serde_json::from_slice(&body.0).map_err(|e| Refusal {
            code: Code::MALFORMED_JSON,
            detail: format!("{}: {e}", crate::fetch::shown(url)),
        })?;
        Ok((doc, body.1))
    }

    /// A small document read whole, and the next page it names.
    fn document(&self, p: Provider, url: &str) -> Result<(Vec<u8>, Option<String>)> {
        let mut body = Vec::new();
        let next = self.get(p, url, None, &mut |at, frame| {
            body.truncate(at as usize);
            if body.len() + frame.len() > DOCUMENT_BYTES {
                return refuse(
                    Code::SIZE_CAP,
                    format!("{}: more than {DOCUMENT_BYTES} bytes", crate::fetch::shown(url)),
                );
            }
            body.extend_from_slice(frame);
            Ok(())
        })?;
        Ok((body, next))
    }
}

fn next_link(header: &str) -> Option<String> {
    header.split(',').find_map(|part| {
        let (target, params) = part.trim().split_once('>')?;
        (params.contains("rel=\"next\"") || params.contains("rel=next"))
            .then(|| target.trim_start_matches('<').to_string())
    })
}

#[derive(Deserialize)]
struct Revision {
    sha: String,
    /// Its model card's metadata.
    #[serde(default, rename = "cardData")]
    card: serde_json::Value,
}

impl Revision {
    /// The trigger its card states: `instance_prompt`, which diffusers' and ai-toolkit's LoRA trainers write.
    fn trigger(&self) -> Vec<String> {
        let said = |v: &serde_json::Value| v.as_str().map(str::trim).filter(|t| !t.is_empty()).map(str::to_owned);
        match &self.card["instance_prompt"] {
            serde_json::Value::Array(all) => all.iter().filter_map(said).collect(),
            one => said(one).into_iter().collect(),
        }
    }
}

#[derive(Deserialize)]
struct TreeRow {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    size: Option<u64>,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CivitaiVersion {
    files: Vec<CivitaiFile>,
    #[serde(default)]
    trained_words: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CivitaiFile {
    id: u64,
    name: String,
    #[serde(default)]
    primary: bool,
    download_url: Option<String>,
    #[serde(default)]
    hashes: BTreeMap<String, String>,
}

/// The source pinned (`hf://…@<commit>/<path>`; a local one its absolute path, which no document may
/// record), and every member it may select from. `exact` is true when the source names one file.
pub struct Listing {
    pub pinned: String,
    pub root: String,
    pub exact: bool,
    pub members: Vec<Member>,
    /// The words its provider says a LoRA's prompt uses (Civitai's `trainedWords`, a Hugging Face
    /// card's `instance_prompt`): display metadata for the Hub, never the header.
    pub trigger: Vec<String>,
}

/// Pins `spec` and lists every member it may select from.
pub fn list(spec: &Spec, access: &Access) -> Result<Listing> {
    list_in(spec, &Scope::new(access, None))
}

fn list_in(spec: &Spec, access: &Scope<'_>) -> Result<Listing> {
    access.check()?;
    match spec {
        Spec::Hf {
            org,
            repo,
            revision,
            path,
        } => {
            let base = access.base(Provider::Hf);
            let url = format!("{base}/api/models/{org}/{repo}/revision/{revision}");
            // A pinned commit needs no answer: one that fails leaves the source without its card's trigger.
            let (commit, trigger) = if hex40(revision) {
                let card = access.get_json::<Revision>(Provider::Hf, &url).map(|(r, _)| r.trigger());
                (revision.to_ascii_lowercase(), card.unwrap_or_default())
            } else {
                let (r, _): (Revision, _) = access.get_json(Provider::Hf, &url)?;
                if !hex40(&r.sha) {
                    return refuse(
                        Code::MISSING_FIELD,
                        format!("hf://{org}/{repo}@{revision} names no commit"),
                    );
                }
                let trigger = r.trigger();
                (r.sha, trigger)
            };
            let mut page = Some(format!(
                "{base}/api/models/{org}/{repo}/tree/{commit}?recursive=true"
            ));
            let mut members = Vec::new();
            while let Some(url) = page {
                let (rows, next): (Vec<TreeRow>, _) = access.get_json(Provider::Hf, &url)?;
                for row in rows.into_iter().filter(|r| r.kind == "file") {
                    if let Some(lfs) = &row.lfs {
                        if lfs.oid.bytes().all(|b| b == b'*') {
                            return refuse(
                                Code::CREDENTIAL_REQUIRED,
                                format!("{}: gated: accept its terms on Hugging Face, and supply a token (HF_TOKEN, or `huggingface_token` in cozy's config, on the computer that sent it)", row.path),
                            );
                        }
                    }
                    members.push(Member {
                        at: At::Remote {
                            url: format!(
                                "{base}/{org}/{repo}/resolve/{commit}/{}",
                                url_path(&row.path)
                            ),
                            provider: Provider::Hf,
                        },
                        length: row.lfs.as_ref().map(|l| l.size).or(row.size),
                        sha256: row.lfs.map(|l| l.oid),
                        path: row.path,
                    });
                }
                page = next;
            }
            let exact = members.iter().any(|m| &m.path == path);
            members.retain(|m| exact || path.is_empty() || m.path.starts_with(&format!("{path}/")));
            if members.is_empty() {
                return refuse(
                    Code::MISSING_TENSOR,
                    format!("hf://{org}/{repo}@{commit}/{path} holds no file"),
                );
            }
            let pinned = format!(
                "hf://{org}/{repo}@{commit}{}",
                if path.is_empty() {
                    String::new()
                } else {
                    format!("/{path}")
                }
            );
            Ok(Listing {
                pinned,
                root: path.clone(),
                exact,
                members,
                trigger,
            })
        }
        Spec::HfDataset {
            org,
            repo,
            revision,
            path,
        } => {
            let base = access.base(Provider::Hf);
            let url = format!(
                "{base}/api/datasets/{}/{}/revision/{}",
                url_segment(org),
                url_segment(repo),
                url_segment(revision)
            );
            let commit = if hex40(revision) {
                revision.to_ascii_lowercase()
            } else {
                let (r, _): (Revision, _) = access.get_json(Provider::Hf, &url)?;
                if !hex40(&r.sha) {
                    return refuse(
                        Code::MISSING_FIELD,
                        format!("hf://datasets/{org}/{repo}@{revision} names no commit"),
                    );
                }
                r.sha
            };
            let mut page = Some(format!(
                "{base}/api/datasets/{}/{}/tree/{commit}?recursive=true",
                url_segment(org),
                url_segment(repo)
            ));
            let mut members = Vec::new();
            while let Some(url) = page {
                let (rows, next): (Vec<TreeRow>, _) = access.get_json(Provider::Hf, &url)?;
                for row in rows.into_iter().filter(|r| r.kind == "file") {
                    if let Some(lfs) = &row.lfs {
                        if lfs.oid.bytes().all(|b| b == b'*') {
                            return refuse(
                                Code::CREDENTIAL_REQUIRED,
                                format!("{}: gated: accept its terms on Hugging Face, and supply a token (HF_TOKEN, or `huggingface_token` in cozy's config, on the computer that sent it)", row.path),
                            );
                        }
                    }
                    members.push(Member {
                        at: At::Remote {
                            url: format!(
                                "{base}/datasets/{}/{}/resolve/{commit}/{}",
                                url_segment(org),
                                url_segment(repo),
                                url_path(&row.path)
                            ),
                            provider: Provider::Hf,
                        },
                        length: row.lfs.as_ref().map(|l| l.size).or(row.size),
                        sha256: row.lfs.map(|l| l.oid),
                        path: row.path,
                    });
                }
                page = next;
            }
            let exact = !path.is_empty() && members.iter().any(|m| &m.path == path);
            if exact {
                members.retain(|m| &m.path == path);
            } else if !path.is_empty() {
                let prefix = format!("{path}/");
                members.retain(|m| m.path.starts_with(&prefix));
            }
            if members.is_empty() {
                return refuse(
                    Code::MISSING_TENSOR,
                    format!("hf://datasets/{org}/{repo}@{commit}/{path} holds no file"),
                );
            }
            let pinned = format!(
                "hf://datasets/{org}/{repo}@{commit}{}",
                if path.is_empty() {
                    String::new()
                } else {
                    format!("/{path}")
                }
            );
            Ok(Listing {
                pinned,
                root: path.clone(),
                exact,
                members,
                trigger: vec![],
            })
        }
        Spec::Civitai { version, file } => {
            let base = access.base(Provider::Civitai);
            let (doc, _): (CivitaiVersion, _) = access.get_json(
                Provider::Civitai,
                &format!("{base}/api/v1/model-versions/{version}"),
            )?;
            let safetensors = |f: &&CivitaiFile| f.name.to_ascii_lowercase().ends_with(".safetensors");
            let weights: Vec<&CivitaiFile> = doc.files.iter().filter(safetensors).collect();
            let primary: Vec<&&CivitaiFile> = weights.iter().filter(|f| f.primary).collect();
            // The file it names; else its only safetensors, flagged or not; else its primary one.
            let chosen = match (file, weights.as_slice(), primary.as_slice()) {
                (Some(id), ..) => doc.files.iter().find(|f| f.id == *id),
                (None, [one], _) => Some(*one),
                (None, _, [one]) => Some(**one),
                _ => None,
            };
            let Some(f) = chosen else {
                let has: Vec<String> = doc.files.iter().map(|f| format!("{} ({})", f.id, f.name)).collect();
                return refuse(
                    Code::MISSING_TENSOR,
                    format!(
                        "civitai://{version}: no single safetensors file to take: name one, civitai://{version}/<file id>; it holds {}",
                        has.join(", ")
                    ),
                );
            };
            if f.name.contains(['/', '\\']) || f.name.starts_with('.') {
                return not(format!("Civitai file name {:?}", f.name));
            }
            let url = f
                .download_url
                .clone()
                .unwrap_or_else(|| format!("{base}/api/download/models/{version}?fileId={}", f.id));
            let member = Member {
                path: f.name.clone(),
                at: At::Remote {
                    url,
                    provider: Provider::Civitai,
                },
                length: None,
                sha256: f.hashes.get("SHA256").map(|h| h.to_ascii_lowercase()),
            };
            Ok(Listing {
                pinned: format!("civitai://{version}/{}", f.id),
                root: String::new(),
                exact: true,
                members: vec![member],
                trigger: doc.trained_words.iter().map(|w| w.trim().to_owned()).filter(|w| !w.is_empty()).collect(),
            })
        }
        Spec::Url(url) => {
            let name = url
                .split(['?', '#'])
                .next()
                .unwrap_or("")
                .rsplit('/')
                .next()
                .unwrap_or("");
            if name.is_empty() || name.starts_with('.') {
                return not(format!("{}: names no file", crate::fetch::shown(url)));
            }
            let member = Member {
                path: name.to_string(),
                at: At::Remote {
                    url: url.clone(),
                    provider: Provider::Web,
                },
                length: None,
                sha256: None,
            };
            Ok(Listing {
                pinned: url.clone(),
                root: String::new(),
                exact: true,
                members: vec![member],
                trigger: vec![],
            })
        }
        Spec::Local(path) => {
            let path = path
                .canonicalize()
                .map_err(|e| crate::err::classify_io(format!("open {}", path.display()), e))?;
            let mut members = Vec::new();
            let exact = path.is_file();
            let mut root = String::new();
            if exact {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("source")
                    .to_string();
                let parent = path.parent().expect("a canonical file has a parent");
                // A file inside a declared model directory keeps that directory's loading
                // data and any indexed shards. An arbitrary loose file remains a lone input.
                let context = ["config.json", "adapter_config.json", "model_index.json"].iter().any(|name| parent.join(name).is_file())
                    || std::fs::read_dir(parent).map_err(|e| crate::err::classify_io("list source context", e))?
                        .filter_map(std::result::Result::ok).any(|entry| entry.file_name().to_string_lossy().contains(".safetensors.index"));
                if context {
                    root = name;
                    walk(parent, parent, &mut members)?;
                } else { members.push(Member {
                    path: name,
                    at: At::Local(path.clone()),
                    length: None,
                    sha256: None,
                }); }
            } else {
                walk(&path, &path, &mut members)?;
            }
            Ok(Listing {
                pinned: path.display().to_string(),
                root,
                exact,
                members,
                trigger: vec![],
            })
        }
    }
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<Member>) -> Result<()> {
    let io = |e| crate::err::classify_io(format!("list {}", dir.display()), e);
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(io)?
        .collect::<std::io::Result<_>>()
        .map_err(io)?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        // Hidden folders are tools' state (`.git`, `.cache`); hidden files (`.gitattributes`)
        // are the model's.
        let hidden = entry.file_name().to_string_lossy().starts_with('.');
        if path.is_dir() && hidden {
            continue;
        }
        if path.is_dir() {
            walk(root, &path, out)?;
        } else if let Ok(relative) = path.strip_prefix(root) {
            out.push(Member {
                path: relative.to_string_lossy().replace('\\', "/"),
                at: At::Local(path.clone()),
                length: None,
                sha256: None,
            });
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------ download

/// `m` landed at `dest`, telling `landed` how many of its bytes are here and verified as they
/// are: a kept prefix as it is read again for the digest, then each frame as it arrives. The
/// digest is taken as the bytes land, so nothing is read twice.
fn land_in(m: &Member, dest: &Path, access: &Scope<'_>, landed: &mut (dyn FnMut(u64) + Send)) -> Result<PathBuf> {
    access.check()?;
    let (url, provider) = match &m.at {
        At::Local(path) => return Ok(path.clone()),
        At::Remote { url, provider } => (url, *provider),
    };
    let io = |e| crate::err::classify_io(format!("write {}", dest.display()), e);
    // What the disk refused looks whole until it leaves memory: nothing of it is kept to resume from.
    let refused = |e| {
        let _ = std::fs::remove_file(dest);
        io(e)
    };
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let have = std::fs::metadata(dest).map(|md| md.len()).unwrap_or(0);
    // A whole file the provider states a digest for is only verified; a shorter one resumes.
    let whole = m.length == Some(have) && m.sha256.is_some();
    let from = if whole || m.length.is_some_and(|l| have < l) { have } else { 0 };
    let verify = m.sha256.is_some();
    let mut hash = prefix(dest, from, verify, access, landed)?;
    if !whole {
        let mut out: File = OpenOptions::new().create(true).append(true).open(dest).map_err(io)?;
        out.set_len(from).map_err(io)?;
        let (range, mut end) = ((from > 0).then_some((from, None)), from);
        let mut paced = platform::durable::Paced::default();
        access.get(provider, url, range, &mut |at, frame| {
            if at != end {
                // The origin started the body over.
                out.set_len(at).map_err(io)?;
                hash = prefix(dest, at, verify, access, landed)?;
            }
            out.write_all(frame).map_err(io)?;
            paced.wrote(&out, at, frame.len() as u64).map_err(refused)?;
            hash.update(frame);
            end = at + frame.len() as u64;
            landed(end);
            Ok(())
        })?;
        out.sync_all().map_err(refused)?;
    }
    access.check()?;
    let len = std::fs::metadata(dest).map_err(io)?.len();
    if m.length.is_some_and(|l| l != len) {
        return refuse(
            Code::LENGTH_MISMATCH,
            format!(
                "{}: {len} bytes, the provider states {:?}",
                m.path, m.length
            ),
        );
    }
    if let Some(want) = &m.sha256 {
        let got = crate::sha256::hex(&hash.finish());
        if &got != want {
            std::fs::remove_file(dest).map_err(io)?;
            return refuse(
                Code::OBJECT_CORRUPT,
                format!("{}: sha256 {got}, the provider states {want}", m.path),
            );
        }
    }
    Ok(dest.to_path_buf())
}

/// The digest of the first `upto` bytes of `path` (none read unless `verify`), each MiB told to
/// `landed` as it is read.
fn prefix(path: &Path, upto: u64, verify: bool, access: &Scope<'_>, landed: &mut (dyn FnMut(u64) + Send)) -> Result<crate::sha256::Sha256> {
    use std::io::Read;
    let mut hash = crate::sha256::Sha256::new();
    if upto == 0 || !verify {
        landed(upto);
        return Ok(hash);
    }
    let io = |e| crate::err::classify_io(format!("read {}", path.display()), e);
    let mut file = File::open(path).map_err(io)?.take(upto);
    let (mut buffer, mut read) = (vec![0u8; 1 << 20], 0);
    loop {
        access.check()?;
        match file.read(&mut buffer) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                // Kept, it would fail like this at every resume.
                let _ = std::fs::remove_file(path);
                return Err(io(e));
            }
            Ok(0) => return Ok(hash),
            Ok(n) => {
                hash.update(&buffer[..n]);
                read += n as u64;
                landed(read);
            }
        }
    }
}

/// Downloads `m` into `dest` while streaming SHA-256 computation over every byte.
///
/// Always returns `(sha256_hex, length_bytes)`. If `m.length` or `m.sha256` is known, verifies
/// them strictly and removes `dest` on hash mismatch. For local members, streams `src` to compute
/// its digest without copying.
pub fn download_verified(
    m: &Member,
    dest: &Path,
    access: &Access,
    landed: &mut (dyn FnMut(u64) + Send),
) -> Result<(String, u64)> {
    let scope = Scope::new(access, None);
    scope.check()?;
    let (url, provider) = match &m.at {
        At::Local(src) => {
            use std::io::Read as _;
            let io = |e| crate::err::classify_io(format!("read {}", src.display()), e);
            let mut file = File::open(src).map_err(io)?;
            let mut hash = crate::sha256::Sha256::new();
            let mut buf = vec![0u8; 1 << 20];
            let mut total = 0u64;
            loop {
                scope.check()?;
                match file.read(&mut buf).map_err(io)? {
                    0 => break,
                    n => {
                        hash.update(&buf[..n]);
                        total += n as u64;
                        landed(total);
                    }
                }
            }
            let got = crate::sha256::hex(&hash.finish());
            if let Some(want) = &m.sha256 {
                if &got != want {
                    return refuse(
                        Code::OBJECT_CORRUPT,
                        format!("{}: sha256 {got}, expected {want}", m.path),
                    );
                }
            }
            return Ok((got, total));
        }
        At::Remote { url, provider } => (url, *provider),
    };
    use std::io::Seek as _;
    let io = |e| crate::err::classify_io(format!("write {}", dest.display()), e);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let mut out = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(dest)
        .map_err(io)?;
    let mut hash = crate::sha256::Sha256::new();
    let mut end = 0u64;
    let mut paced = platform::durable::Paced::default();
    scope.get(provider, url, None, &mut |at, frame| {
        if at != end {
            // Rewind file length AND cursor so an HTTP retry never leaves a sparse NUL hole.
            out.set_len(at).map_err(io)?;
            out.seek(std::io::SeekFrom::Start(at)).map_err(io)?;
            hash = prefix(dest, at, true, &scope, landed)?;
        }
        out.write_all(frame).map_err(io)?;
        paced.wrote(&out, at, frame.len() as u64).map_err(io)?;
        hash.update(frame);
        end = at + frame.len() as u64;
        landed(end);
        Ok(())
    })?;
    out.sync_all().map_err(io)?;
    scope.check()?;
    let len = std::fs::metadata(dest).map_err(io)?.len();
    if m.length.is_some_and(|l| l != len) {
        let _ = std::fs::remove_file(dest);
        return refuse(
            Code::LENGTH_MISMATCH,
            format!("{}: {len} bytes, the provider states {:?}", m.path, m.length),
        );
    }
    let got = crate::sha256::hex(&hash.finish());
    if let Some(want) = &m.sha256 {
        if &got != want {
            let _ = std::fs::remove_file(dest);
            return refuse(
                Code::OBJECT_CORRUPT,
                format!("{}: sha256 {got}, the provider states {want}", m.path),
            );
        }
    }
    Ok((got, len))
}

/// Bytes `from..to` of a remote member.
pub fn read_range(m: &Member, from: u64, to: u64, access: &Access) -> Result<Vec<u8>> {
    let At::Remote { url, provider } = &m.at else {
        return refuse(
            Code::SOURCE_NOT_ALLOWED,
            format!("{} is not remote", m.path),
        );
    };
    let access = Scope::new(access, None);
    let mut out = Vec::new();
    access.get(
        *provider,
        url,
        Some((from, Some(to.saturating_sub(1)))),
        &mut |at, frame| {
            out.truncate((at - from) as usize);
            out.extend_from_slice(frame);
            Ok(())
        },
    )?;
    Ok(out)
}

/// A repository path as a URL path: each byte outside RFC 3986's unreserved set and `/` percent-encoded, so a file named
/// in any script (`Minimax h3多参考双采打斗工作流.json`) is fetched, never refused as not ASCII.
fn url_path(path: &str) -> String {
    path.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// A single URL path segment (also percent-encoding `/` as `%2F` for revisions such as `refs/convert/parquet`).
fn url_segment(segment: &str) -> String {
    segment
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod selection_tests {
    use super::*;

    #[test]
    fn hf_dataset_spec_parsing_and_model_parsing_compatibility() {
        // Model specs remain unchanged.
        assert_eq!(
            parse("hf://black-forest-labs/FLUX.1-dev").unwrap(),
            Spec::Hf {
                org: "black-forest-labs".into(),
                repo: "FLUX.1-dev".into(),
                revision: "main".into(),
                path: "".into(),
            }
        );
        assert_eq!(
            parse("https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/v1/vae").unwrap(),
            Spec::Hf {
                org: "black-forest-labs".into(),
                repo: "FLUX.1-dev".into(),
                revision: "v1".into(),
                path: "vae".into(),
            }
        );

        // Dataset hf:// specs.
        assert_eq!(
            parse("hf://datasets/cozy-creator/eval-bench").unwrap(),
            Spec::HfDataset {
                org: "cozy-creator".into(),
                repo: "eval-bench".into(),
                revision: "main".into(),
                path: "".into(),
            }
        );
        assert_eq!(
            parse("hf://datasets/cozy-creator/eval-bench@v2.0/train/0001.png").unwrap(),
            Spec::HfDataset {
                org: "cozy-creator".into(),
                repo: "eval-bench".into(),
                revision: "v2.0".into(),
                path: "train/0001.png".into(),
            }
        );
        assert_eq!(
            parse("hf://datasets/cozy-creator/eval-bench/images/").unwrap(),
            Spec::HfDataset {
                org: "cozy-creator".into(),
                repo: "eval-bench".into(),
                revision: "main".into(),
                path: "images".into(),
            }
        );

        // Dataset https://huggingface.co & hf.co specs.
        assert_eq!(
            parse("https://huggingface.co/datasets/shi-labs/DPG-Bench").unwrap(),
            Spec::HfDataset {
                org: "shi-labs".into(),
                repo: "DPG-Bench".into(),
                revision: "main".into(),
                path: "".into(),
            }
        );
        assert_eq!(
            parse("https://huggingface.co/datasets/shi-labs/DPG-Bench/tree/main/prompts").unwrap(),
            Spec::HfDataset {
                org: "shi-labs".into(),
                repo: "DPG-Bench".into(),
                revision: "main".into(),
                path: "prompts".into(),
            }
        );
        assert_eq!(
            parse("https://huggingface.co/datasets/shi-labs/DPG-Bench/blob/abc123/prompts/01.txt").unwrap(),
            Spec::HfDataset {
                org: "shi-labs".into(),
                repo: "DPG-Bench".into(),
                revision: "abc123".into(),
                path: "prompts/01.txt".into(),
            }
        );
        assert_eq!(
            parse("https://hf.co/datasets/shi-labs/DPG-Bench/resolve/v1/manifest.json").unwrap(),
            Spec::HfDataset {
                org: "shi-labs".into(),
                repo: "DPG-Bench".into(),
                revision: "v1".into(),
                path: "manifest.json".into(),
            }
        );

        // Malformed dataset specs are refused.
        assert!(parse("hf://datasets/only-org").is_err());
        assert!(parse("hf://datasets//repo").is_err());
        assert!(parse("hf://datasets/org/@main").is_err());
        assert!(parse("hf://datasets/org/repo@").is_err());

        // Regression (#4): org named `datasets` on huggingface.co parses as model Spec::Hf directly.
        assert_eq!(
            parse("https://huggingface.co/datasets/my-model").unwrap(),
            Spec::Hf {
                org: "datasets".into(),
                repo: "my-model".into(),
                revision: "main".into(),
                path: "".into(),
            }
        );
        assert_eq!(
            parse("https://huggingface.co/datasets/my-model/tree/main/weights.safetensors").unwrap(),
            Spec::Hf {
                org: "datasets".into(),
                repo: "my-model".into(),
                revision: "main".into(),
                path: "weights.safetensors".into(),
            }
        );

        // Regression (#4): slash revisions (refs/convert/parquet, refs/pr/1) & URL fragments (#...).
        assert_eq!(
            parse("hf://datasets/acme/bench@refs/convert/parquet/default/train.parquet").unwrap(),
            Spec::HfDataset {
                org: "acme".into(),
                repo: "bench".into(),
                revision: "refs/convert/parquet".into(),
                path: "default/train.parquet".into(),
            }
        );
        assert_eq!(
            parse("https://huggingface.co/datasets/acme/bench/tree/refs/pr/1/images#section").unwrap(),
            Spec::HfDataset {
                org: "acme".into(),
                repo: "bench".into(),
                revision: "refs/pr/1".into(),
                path: "images".into(),
            }
        );
        assert_eq!(
            parse("https://huggingface.co/datasets/acme/bench#dataset-card").unwrap(),
            Spec::HfDataset {
                org: "acme".into(),
                repo: "bench".into(),
                revision: "main".into(),
                path: "".into(),
            }
        );
        assert_eq!(
            parse("https://huggingface.co/datasets/acme/bench/blob/main/manifest.json?download=true#L1").unwrap(),
            Spec::HfDataset {
                org: "acme".into(),
                repo: "bench".into(),
                revision: "main".into(),
                path: "manifest.json".into(),
            }
        );
    }

    #[test]
    fn hf_dataset_list_pagination_redirect_auth_stripping_and_sha_verify() {
        use std::io::{BufRead as _, Write as _};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let commit = "a".repeat(40);
        let file1_bytes = b"hello dataset image bytes";
        let file1_sha = crate::sha256::hex(&crate::sha256::digest(file1_bytes));
        let file2_bytes = b"{\"suite_name\":\"demo\"}";
        let file2_sha = crate::sha256::hex(&crate::sha256::digest(file2_bytes));

        let hf_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let hf_addr = hf_listener.local_addr().unwrap();
        let cdn_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cdn_addr = cdn_listener.local_addr().unwrap();
        let hf_origin = format!("http://{hf_addr}");
        let cdn_origin = format!("http://{cdn_addr}");

        // Register both mock origins as local for this test process.
        crate::fetch::declare_local([hf_origin.as_str(), cdn_origin.as_str()]).unwrap();

        let hf_auth_seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let cdn_auth_seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let hf_auth_seen_srv = Arc::clone(&hf_auth_seen);
        let cdn_auth_seen_srv = Arc::clone(&cdn_auth_seen);

        let commit_srv = commit.clone();
        let file1_sha_srv = file1_sha.clone();
        let hf_origin_srv = hf_origin.clone();
        let cdn_origin_srv = cdn_origin.clone();

        // Mock HF origin: serves revision (including slash-encoded refs%2Fconvert%2Fparquet),
        // 2-page tree listing, resolve redirect to CDN, and a mid-stream truncated response that
        // forces an HTTP retry (exercising #2 seek-after-set_len).
        let hf_server = std::thread::spawn(move || {
            let mut retry_served_partial = false;
            for _ in 0..9 {
                let (mut stream, _) = hf_listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let mut auth = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.eq_ignore_ascii_case("authorization") {
                            auth = Some(v.trim().to_string());
                        }
                    }
                }
                hf_auth_seen_srv.lock().unwrap().push(auth);
                let path = req_line.split_whitespace().nth(1).unwrap_or("");
                if path == "/api/datasets/acme/bench/revision/main"
                    || path == "/api/datasets/acme/bench/revision/refs%2Fconvert%2Fparquet"
                {
                    let body = format!(r#"{{"sha":"{commit_srv}"}}"#);
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .unwrap();
                } else if path == format!("/api/datasets/acme/bench/tree/{commit_srv}?recursive=true") {
                    let body = format!(
                        r#"[{{"type":"file","path":"images/0001.png","size":{},"lfs":{{"oid":"{file1_sha_srv}","size":{}}}}}]"#,
                        file1_bytes.len(),
                        file1_bytes.len()
                    );
                    let next = format!("{hf_origin_srv}/api/datasets/acme/bench/tree/{commit_srv}?recursive=true&cursor=2");
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nLink: <{next}>; rel=\"next\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .unwrap();
                } else if path == format!("/api/datasets/acme/bench/tree/{commit_srv}?recursive=true&cursor=2") {
                    let body = format!(
                        r#"[{{"type":"file","path":"manifest.json","size":{}}}]"#,
                        file2_bytes.len()
                    );
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .unwrap();
                } else if path == format!("/datasets/acme/bench/resolve/{commit_srv}/images/0001.png") {
                    write!(
                        stream,
                        "HTTP/1.1 302 Found\r\nLocation: {cdn_origin_srv}/lfs/0001.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                    .unwrap();
                } else if path == format!("/datasets/acme/bench/resolve/{commit_srv}/manifest.json") {
                    if !retry_served_partial {
                        // First attempt sends truncated body (missing remaining bytes) -> triggers retry from offset 0!
                        retry_served_partial = true;
                        write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            file2_bytes.len()
                        )
                        .unwrap();
                        stream.write_all(&file2_bytes[..5]).unwrap();
                    } else {
                        // Second attempt sends full body from byte 0 (no Range resume), verifying no NUL hole!
                        write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            file2_bytes.len()
                        )
                        .unwrap();
                        stream.write_all(file2_bytes).unwrap();
                    }
                } else {
                    panic!("unexpected HF request path: {path}");
                }
            }
        });

        // Mock CDN origin: serves redirected LFS blob and records whether Authorization leaked.
        let cdn_server = std::thread::spawn(move || {
            let (mut stream, _) = cdn_listener.accept().unwrap();
            let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            reader.read_line(&mut req_line).unwrap();
            let mut auth = None;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.eq_ignore_ascii_case("authorization") {
                        auth = Some(v.trim().to_string());
                    }
                }
            }
            cdn_auth_seen_srv.lock().unwrap().push(auth);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                file1_bytes.len()
            )
            .unwrap();
            stream.write_all(file1_bytes).unwrap();
        });

        let access = Access {
            huggingface: hf_origin,
            huggingface_token: "bearer hf_secret_token".into(),
            ..Default::default()
        };
        let spec = parse("hf://datasets/acme/bench").unwrap();
        let listing = list(&spec, &access).unwrap();
        assert_eq!(listing.pinned, format!("hf://datasets/acme/bench@{commit}"));
        assert_eq!(listing.members.len(), 2);
        assert_eq!(listing.members[0].path, "images/0001.png");
        assert_eq!(listing.members[0].sha256.as_deref(), Some(file1_sha.as_str()));
        assert_eq!(listing.members[1].path, "manifest.json");
        assert_eq!(listing.members[1].sha256, None);

        let dir = tempfile::tempdir().unwrap();
        let (got_sha1, got_len1) = download_verified(
            &listing.members[0],
            &dir.path().join("0001.png"),
            &access,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(got_sha1, file1_sha);
        assert_eq!(got_len1, file1_bytes.len() as u64);

        let manifest_dest = dir.path().join("manifest.json");
        let (got_sha2, got_len2) = download_verified(
            &listing.members[1],
            &manifest_dest,
            &access,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(got_sha2, file2_sha);
        assert_eq!(got_len2, file2_bytes.len() as u64);
        // Verify exact on-disk bytes after mid-stream retry (no sparse NUL holes).
        assert_eq!(std::fs::read(&manifest_dest).unwrap(), file2_bytes);

        // Regression (#3 & #4): single-file spec with slash-containing revision (`refs/convert/parquet`)
        // encodes `%2F` on the revision endpoint and retains ONLY the exact matching file.
        let single_spec = parse("hf://datasets/acme/bench@refs/convert/parquet/manifest.json").unwrap();
        let single_listing = list(&single_spec, &access).unwrap();
        assert!(single_listing.exact);
        assert_eq!(single_listing.members.len(), 1);
        assert_eq!(single_listing.members[0].path, "manifest.json");

        hf_server.join().unwrap();
        cdn_server.join().unwrap();

        // HF origin received the bearer token on every request.
        let hf_seen = hf_auth_seen.lock().unwrap();
        assert_eq!(hf_seen.len(), 9);
        assert!(hf_seen.iter().all(|h| h.as_deref() == Some("Bearer hf_secret_token")));
        // Redirected CDN origin NEVER received the HF bearer token.
        let cdn_seen = cdn_auth_seen.lock().unwrap();
        assert_eq!(cdn_seen.as_slice(), &[None]);
    }
}

fn read_small_in(m: &Member, access: &Scope<'_>) -> Result<Vec<u8>> {
    access.check()?;
    match &m.at {
        At::Local(path) => std::fs::read(path)
            .map_err(|e| crate::err::classify_io(format!("read {}", path.display()), e)),
        At::Remote { url, provider } => Ok(access.document(*provider, url)?.0),
    }
}
