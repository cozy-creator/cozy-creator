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
    /// Provider credentials as the environment holds them for each provider's host.
    pub fn from_env() -> Access {
        let access = Access::default();
        let bearer = |base: &str| {
            crate::fetch::token::env_token(base).map_or_else(String::new, |t| format!("bearer {t}"))
        };
        Access {
            huggingface_token: bearer(&access.huggingface),
            civitai_token: bearer(&access.civitai),
            ..access
        }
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

pub(super) struct Scope<'a> {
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
    pub(super) fn new(access: &'a Access, stop: Option<&'a (dyn Fn() -> bool + Sync)>) -> Self {
        Self { access, stop }
    }

    pub(super) fn check(&self) -> Result<()> {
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

    pub(super) fn list(&self, spec: &Spec) -> Result<Listing> {
        list_in(spec, self)
    }
    pub(super) fn land(&self, member: &Member, dest: &Path, landed: &mut (dyn FnMut(u64) + Send)) -> Result<PathBuf> {
        land_in(member, dest, self, landed)
    }
    pub(super) fn read_small(&self, member: &Member) -> Result<Vec<u8>> {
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

/// The source pinned (`hf://…@<commit>/<path>`), and every member it may select from.
/// `exact` is true when the source names one file.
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

// ------------------------------------------------------------------------------ selection

/// Weights in a format the import does not read: other serializations of the weights it
/// converts from safetensors. They are the only files of a source a model does not keep.
const OTHER_WEIGHTS: [&str; 15] = [
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".onnx_data",
    ".onnx.data",
    ".msgpack",
    ".h5",
    ".gguf",
    ".ot",
    ".tflite",
    ".xml",
    ".pb",
    ".cozytensors",
];

/// A safetensors weights file, or its index.
pub(crate) fn weights(path: &str) -> bool {
    path.contains(".safetensors")
}

/// Other serializations of the weights, and their indexes (`pytorch_model.bin.index.json`).
fn other_weights(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    // Tokenizer binary assets are model data rather than another weight serialization.
    if lower.rsplit('/').next().is_some_and(|n| n.starts_with("tokenizer") && n.ends_with(".bin")) { return false; }
    (OTHER_WEIGHTS.iter()).any(|e| lower.ends_with(e) || lower.contains(&format!("{e}.index")))
}

/// Whether `path` is a Diffusers pipeline index (`model_index.json` / `modular_model_index.json`).
fn is_pipeline_index(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    let lower = name.to_ascii_lowercase();
    [super::PIPELINE_FILE, super::MODULAR_INDEX].contains(&lower.as_str())
}

/// A non-index configuration or runtime data file beside weights: configs, tokenizers,
/// templates, licenses — never weights, other serializations of weights, or pipeline indexes
/// (pipeline indexes are pulled explicitly in `Files::Configs`, never into `listing.exact`
/// single-file imports such as a root-level LoRA beside `model_index.json`).
fn config(path: &str) -> bool {
    if weights(path) || other_weights(path) || is_pipeline_index(path) {
        return false;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    let lower = name.to_ascii_lowercase();
    super::run_data(path) || lower.starts_with("license")
}

/// What `select` keeps besides the weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Files {
    /// Every other file of the source, byte-exact: configs, tokenizers, README, LICENSE, code,
    /// assets. Only other serializations of the weights are dropped.
    All,
    /// The configurations beside the selected weights (a converter's reference).
    Configs,
}

/// `Some(variant)` of a Diffusers/Transformers weights file or index:
/// `diffusion_pytorch_model.fp16-00001-of-00002.safetensors` and
/// `model.safetensors.index.fp16.json` are `Some(Some("fp16"))`; other files are `None`. Qwen3.5's
/// `model.safetensors-00001-of-00002.safetensors` is a shard of the plain `model.safetensors`.
fn variant(path: &str) -> Option<Option<&str>> {
    let name = path.rsplit('/').next().unwrap_or(path);
    let (stem, variant) = match name.split_once(".safetensors.index") {
        Some((stem, rest)) => (stem, rest.strip_suffix(".json")?.strip_prefix('.')),
        None => {
            let stem = name.strip_suffix(".safetensors")?;
            let stem = match stem
                .rsplit_once("-of-")
                .and_then(|(head, _)| head.rsplit_once('-'))
            {
                Some((head, part)) if part.bytes().all(|b| b.is_ascii_digit()) => {
                    head.strip_suffix(".safetensors").unwrap_or(head)
                }
                _ => stem,
            };
            match stem.split_once('.') {
                Some((stem, variant)) => (stem, Some(variant)),
                None => (stem, None),
            }
        }
    };
    ["model", "diffusion_pytorch_model", "pytorch_model"]
        .contains(&stem)
        .then_some(variant)
}

/// A GGUF file's precision by its name (`…-Q8_0.gguf`, `…-F16.gguf`), as the lane rule ranks it:
/// 16-bit, then the most bits of a quantization; F32 only when nothing else is there.
fn gguf_bits(path: &str) -> u32 {
    let name = path.rsplit('/').next().unwrap_or(path).to_ascii_uppercase();
    let stem = name.strip_suffix(".GGUF").unwrap_or(&name);
    let last = stem.rsplit(['-', '.']).find(|part| part.starts_with('Q') || part.ends_with("F16") || part == &"F32");
    match last {
        Some("F16" | "BF16") => 16,
        Some(part) => part.strip_prefix('Q').and_then(|q| q.chars().next()?.to_digit(10)).unwrap_or(1),
        None => 1,
    }
}

/// Keeps one weights variant per folder: `variant` if the folder has it, else the plain one,
/// else the folder's only variant.
fn one_variant(members: Vec<Member>, want: Option<&str>) -> Vec<Member> {
    let mut by_folder: BTreeMap<String, Vec<Option<String>>> = BTreeMap::new();
    for m in &members {
        if let Some(v) = variant(&m.path) {
            by_folder
                .entry(folder(&m.path).into())
                .or_default()
                .push(v.map(str::to_string));
        }
    }
    let pick: BTreeMap<String, Option<String>> = by_folder
        .into_iter()
        .map(|(f, mut vs)| {
            vs.sort();
            vs.dedup();
            let chosen = match want {
                Some(w) if vs.iter().any(|v| v.as_deref() == Some(w)) => Some(w.to_string()),
                _ if vs.contains(&None) => None,
                _ if vs.len() == 1 => vs[0].clone(),
                _ => None,
            };
            (f, chosen)
        })
        .collect();
    members
        .into_iter()
        .filter(|m| match variant(&m.path) {
            Some(v) => pick.get(folder(&m.path)).is_some_and(|p| p.as_deref() == v),
            None => true,
        })
        .collect()
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(f, _)| f)
}

#[derive(Deserialize)]
struct ModularSpec {
    subfolder: Option<String>,
}

/// The component folders a Diffusers index names.
pub(crate) fn index_folders(doc: &[u8]) -> Result<Vec<String>> {
    let doc: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(doc).map_err(|e| Refusal {
            code: Code::MALFORMED_JSON,
            detail: format!("pipeline index: {e}"),
        })?;
    let mut folders = Vec::new();
    for (name, entry) in doc {
        let Some(row) = entry
            .as_array()
            .filter(|r| r.len() >= 2 && !name.starts_with('_'))
        else {
            continue;
        };
        let sub = row
            .get(2)
            .and_then(|s| serde_json::from_value::<ModularSpec>(s.clone()).ok())
            .and_then(|s| s.subfolder);
        folders.push(sub.unwrap_or(name));
    }
    Ok(folders)
}

/// What the import takes: the named file, else the weights of the layout under the root (a
/// Diffusers pipeline's indexed components, a Transformers model's root files, or every weights
/// file), one variant per folder, and the other files `files` asks for.
pub(crate) fn select(
    listing: Listing,
    variant: Option<&str>,
    files: Files,
    read: &dyn Fn(&Member) -> Result<Vec<u8>>,
) -> Result<Vec<Member>> {
    if listing.exact {
        if listing.root.is_empty() { return Ok(listing.members); }
        let selected = listing.root.as_str();
        let parent = folder(selected);
        let mut required = std::collections::BTreeSet::from([selected.to_owned()]);
        // Selecting an index or one indexed shard selects that entire checkpoint, never a
        // truncated shard. Other loose weight files in the collection stay unselected.
        for index in listing.members.iter().filter(|m| folder(&m.path) == parent && m.path.contains(".safetensors.index") && m.path.ends_with(".json")) {
            let doc: serde_json::Value = serde_json::from_slice(&read(index)?).map_err(|e| Refusal { code: Code::MALFORMED_JSON, detail: format!("{}: {e}", index.path) })?;
            let shards: Vec<_> = doc.get("weight_map").and_then(serde_json::Value::as_object).into_iter().flat_map(|m| m.values())
                .filter_map(serde_json::Value::as_str).map(|p| if parent.is_empty() { p.to_owned() } else { format!("{parent}/{p}") }).collect();
            if index.path == selected || shards.iter().any(|p| p == selected) {
                required.insert(index.path.clone());
                required.extend(shards);
            }
        }
        return Ok(listing.members.into_iter().filter(|m| required.contains(&m.path)
            || ((parent.is_empty() || m.path.starts_with(&format!("{parent}/"))) && config(&m.path))).collect());
    }
    let root = listing.root.as_str();
    let under = |p: &str| {
        if root.is_empty() {
            p.to_string()
        } else {
            format!("{root}/{p}")
        }
    };
    let find = |p: &str| listing.members.iter().find(|m| m.path == under(p));
    let index = find("model_index.json")
        .or_else(|| find("modular_model_index.json"))
        .cloned();
    let keep: Box<dyn Fn(&str) -> bool> = match index {
        Some(index) => {
            let folders: Vec<String> = index_folders(&read(&index)?)?
                .into_iter()
                .map(|f| under(&f))
                .collect();
            Box::new(move |p: &str| {
                p == index.path
                    || folders
                        .iter()
                        .any(|f| folder(p) == f || p.starts_with(&format!("{f}/")))
            })
        }
        None if find("config.json").is_some()
            && listing
                .members
                .iter()
                .any(|m| folder(&m.path) == root && m.path.ends_with(".safetensors")) =>
        {
            let root = root.to_string();
            Box::new(move |p: &str| folder(p) == root)
        }
        None => Box::new(|_: &str| true),
    };
    let gguf = |m: &Member| m.path.to_ascii_lowercase().ends_with(".gguf") && keep(&m.path);
    let ggufs: Vec<Member> = listing
        .members
        .iter()
        .filter(|m| gguf(m))
        .cloned()
        .collect();
    let mut members: Vec<Member> = listing
        .members
        .into_iter()
        .filter(|m| match files {
            _ if weights(&m.path) => keep(&m.path),
            Files::All => !other_weights(&m.path),
            Files::Configs => (config(&m.path) || is_pipeline_index(&m.path)) && keep(&m.path),
        })
        .collect();
    // A GGUF is the model only where no safetensors are, and then one of them: a GGUF repository
    // holds one file per quantization, and this takes the one the lane rule would.
    if files == Files::All && !members.iter().any(|m| m.path.ends_with(".safetensors")) {
        members.extend(ggufs.into_iter().max_by_key(|m| (gguf_bits(&m.path), m.length)));
    }
    Ok(one_variant(members, variant))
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
            paced.wrote(&out, at, frame.len() as u64);
            hash.update(frame);
            end = at + frame.len() as u64;
            landed(end);
            Ok(())
        })?;
        out.sync_all().map_err(io)?;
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
        match file.read(&mut buffer).map_err(io)? {
            0 => return Ok(hash),
            n => {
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
        paced.wrote(&out, at, frame.len() as u64);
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
pub(crate) fn read_range(m: &Member, from: u64, to: u64, access: &Access) -> Result<Vec<u8>> {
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

    fn member(path: &str) -> Member {
        Member { path: path.into(), at: At::Local(PathBuf::from(path)), length: None, sha256: None }
    }

    #[test]
    fn exact_lora_selection_keeps_its_data_and_excludes_eleven_other_weights() {
        let mut members: Vec<_> = (0..12).map(|i| member(&format!("adapter-{i}.safetensors"))).collect();
        members.extend([member("adapter_config.json"), member("tokenizer/custom.vocab"), member("tokenizer.bin"), member("README.md")]);
        let listing = Listing { pinned: "hf://fixture/adapters@0000000000000000000000000000000000000000/adapter-7.safetensors".into(), root: "adapter-7.safetensors".into(), exact: true, members, trigger: vec![] };
        let selected = select(listing, None, Files::All, &|_| unreachable!()).unwrap();
        let paths: Vec<_> = selected.iter().map(|m| m.path.as_str()).collect();
        assert_eq!(paths.iter().filter(|p| p.ends_with(".safetensors")).copied().collect::<Vec<_>>(), ["adapter-7.safetensors"]);
        assert!(paths.contains(&"adapter_config.json"));
        assert!(paths.contains(&"tokenizer/custom.vocab"));
        assert!(paths.contains(&"tokenizer.bin"));
    }

    #[test]
    fn exact_index_or_shard_selects_the_complete_indexed_checkpoint() {
        let index = br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;
        for chosen in ["model.safetensors.index.json", "model-00001-of-00002.safetensors"] {
            let listing = Listing { pinned: "fixture".into(), root: chosen.into(), exact: true,
                members: ["model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "unrelated.safetensors", "config.json", "tokenizer.json"].into_iter().map(member).collect(), trigger: vec![] };
            let selected = select(listing, None, Files::All, &|_| Ok(index.to_vec())).unwrap();
            assert_eq!(selected.len(), 5);
            assert!(!selected.iter().any(|m| m.path == "unrelated.safetensors"));
        }
    }

    #[test]
    fn config_excludes_weights_and_other_weight_formats_while_keeping_configs_and_tokenizers() {
        for idx in ["model_index.json", "modular_model_index.json"] {
            assert!(is_pipeline_index(idx), "expected is_pipeline_index({idx:?}) to be true");
            assert!(!config(idx), "expected config({idx:?}) to be false so exact single-file imports skip pipeline indexes");
        }
        for kept in [
            "LICENSE",
            "LICENSE.md",
            "scheduler/scheduler_config.json",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "tokenizer/tokenizer_config.json",
            "tokenizer/special_tokens_map.json",
            "tokenizer/tokenizer.model",
            "tokenizer/spiece.model",
            "tokenizer/spiece.spm",
            "tokenizer/tokenizer.tiktoken",
            "tokenizer/tokenizer.bin",
            "tokenizer/custom.vocab",
            "chat_template.jinja",
            "unet/config.json",
        ] {
            assert!(config(kept), "expected config({kept:?}) to be true");
        }
        for excluded in [
            "README.md",
            "sd_xl_base_1.0.safetensors",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "unet/model.safetensors.index.json",
            "unet/diffusion_flax_model.msgpack",
            "text_encoder/flax_model.msgpack",
            "unet/model.onnx",
            "unet/model.onnx_data",
            "unet/model.onnx.data",
            "unet/weights.pb",
            "unet/openvino_model.bin",
            "unet/openvino_model.xml",
            "text_encoder/pytorch_model.bin",
            "text_encoder/pytorch_model.bin.index.json",
            "text_encoder/model.pt",
            "text_encoder/model.pth",
            "text_encoder/model.ckpt",
            "text_encoder/model.h5",
            "text_encoder/model.gguf",
            "text_encoder/model.ot",
            "text_encoder/model.tflite",
            "model.cozytensors",
        ] {
            assert!(!config(excluded), "expected config({excluded:?}) to be false");
        }
    }

    #[test]
    fn configs_selection_on_sdxl_reference_excludes_flax_onnx_openvino_and_keeps_index_and_configs() {
        let model_index = br#"{
            "_class_name": "StableDiffusionXLPipeline",
            "scheduler": ["diffusers", "EulerDiscreteScheduler"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "tokenizer_2": ["transformers", "CLIPTokenizer"],
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"]
        }"#;
        let members = [
            "README.md",
            "LICENSE.md",
            "model_index.json",
            "sd_xl_base_1.0.safetensors",
            "sd_xl_base_1.0_0.9vae.safetensors",
            "scheduler/scheduler_config.json",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "text_encoder/model.fp16.safetensors",
            "text_encoder/flax_model.msgpack",
            "text_encoder/model.onnx",
            "text_encoder/openvino_model.bin",
            "text_encoder/openvino_model.xml",
            "text_encoder_2/config.json",
            "text_encoder_2/model.safetensors",
            "text_encoder_2/flax_model.msgpack",
            "text_encoder_2/model.onnx",
            "text_encoder_2/model.onnx_data",
            "text_encoder_2/openvino_model.bin",
            "text_encoder_2/openvino_model.xml",
            "tokenizer/merges.txt",
            "tokenizer/special_tokens_map.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json",
            "tokenizer/tokenizer.model",
            "tokenizer_2/merges.txt",
            "tokenizer_2/special_tokens_map.json",
            "tokenizer_2/tokenizer_config.json",
            "tokenizer_2/vocab.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "unet/diffusion_flax_model.msgpack",
            "unet/model.onnx",
            "unet/model.onnx_data",
            "unet/weights.pb",
            "unet/openvino_model.bin",
            "unet/openvino_model.xml",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "vae/diffusion_flax_model.msgpack",
            "vae_encoder/model.onnx",
            "vae_decoder/model.onnx",
        ]
        .into_iter()
        .map(member)
        .collect();
        let listing = Listing {
            pinned: "hf://stabilityai/stable-diffusion-xl-base-1.0@462165984030d82259a11f4367a4eed129e94a7b".into(),
            root: String::new(),
            exact: false,
            members,
            trigger: vec![],
        };
        let selected = select(listing, None, Files::Configs, &|m| {
            assert_eq!(m.path, "model_index.json");
            Ok(model_index.to_vec())
        })
        .unwrap();
        let non_weights: Vec<&str> = selected
            .iter()
            .filter(|m| !weights(&m.path))
            .map(|m| m.path.as_str())
            .collect();
        let expected_docs = [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "text_encoder/config.json",
            "text_encoder_2/config.json",
            "tokenizer/merges.txt",
            "tokenizer/special_tokens_map.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json",
            "tokenizer/tokenizer.model",
            "tokenizer_2/merges.txt",
            "tokenizer_2/special_tokens_map.json",
            "tokenizer_2/tokenizer_config.json",
            "tokenizer_2/vocab.json",
            "unet/config.json",
            "vae/config.json",
        ];
        assert_eq!(non_weights, expected_docs);
        // Root loose checkpoints are excluded; component safetensors remain only as folder-weight markers.
        assert!(!selected.iter().any(|m| m.path == "sd_xl_base_1.0.safetensors"));
        assert!(!selected.iter().any(|m| m.path == "sd_xl_base_1.0_0.9vae.safetensors"));
        let weighted_folders: Vec<&str> = selected
            .iter()
            .filter(|m| weights(&m.path))
            .map(|m| folder(&m.path))
            .collect();
        assert_eq!(weighted_folders, ["text_encoder", "text_encoder_2", "unet", "vae"]);
    }

    #[test]
    fn configs_selection_does_not_pull_gguf_fallback() {
        let listing = Listing {
            pinned: "hf://fixture/gguf-ref@0000000000000000000000000000000000000000".into(),
            root: String::new(),
            exact: false,
            members: [
                "config.json",
                "tokenizer.json",
                "tokenizer.model",
                "LICENSE",
                "model-Q8_0.gguf",
                "model.onnx",
                "openvino_model.xml",
            ]
            .into_iter()
            .map(member)
            .collect(),
            trigger: vec![],
        };
        let selected = select(listing, None, Files::Configs, &|_| unreachable!()).unwrap();
        let paths: Vec<&str> = selected.iter().map(|m| m.path.as_str()).collect();
        assert_eq!(paths, ["config.json", "tokenizer.json", "tokenizer.model", "LICENSE"]);
    }

    #[test]
    fn exact_selection_beside_model_index_does_not_pull_pipeline_index() {
        let listing = Listing {
            pinned: "hf://stabilityai/stable-diffusion-xl-base-1.0@462165984030d82259a11f4367a4eed129e94a7b".into(),
            root: "sd_xl_offset_example-lora_1.0.safetensors".into(),
            exact: true,
            members: [
                "model_index.json",
                "modular_model_index.json",
                "LICENSE.md",
                "README.md",
                "sd_xl_base_1.0.safetensors",
                "sd_xl_offset_example-lora_1.0.safetensors",
                "unet/config.json",
                "unet/diffusion_pytorch_model.safetensors",
                "unet/diffusion_flax_model.msgpack",
                "unet/model.onnx",
                "unet/openvino_model.xml",
            ]
            .into_iter()
            .map(member)
            .collect(),
            trigger: vec![],
        };
        let selected = select(listing, None, Files::All, &|_| unreachable!()).unwrap();
        let paths: Vec<&str> = selected.iter().map(|m| m.path.as_str()).collect();
        assert!(paths.contains(&"sd_xl_offset_example-lora_1.0.safetensors"));
        assert!(!paths.contains(&"model_index.json"), "exact single-file import must not pull model_index.json");
        assert!(!paths.contains(&"modular_model_index.json"), "exact single-file import must not pull modular_model_index.json");
        assert!(!paths.contains(&"sd_xl_base_1.0.safetensors"));
        assert!(!paths.contains(&"unet/diffusion_flax_model.msgpack"));
        assert!(!paths.contains(&"unet/model.onnx"));
        assert!(!paths.contains(&"unet/openvino_model.xml"));
    }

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
