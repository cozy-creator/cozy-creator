//! One answer per `Idempotency-Key` for every project write (cl-812). A write sent again under its key, the same ask, is answered what
//! it was the first time, across a restart too, and one still going is waited for; nothing is done twice. The same key for another ask
//! is a conflict. A project's write keeps its key in `project.db`, in the transaction of its effect (cl-803), with its answer as its route
//! says it there (`answering`), and its whole answer on that row just after, when that's another; `POST /v1/projects` can keep only a non-secret response
//! inside the created project, never globally. A keyed write goes on to its answer, kept, whether or not its asker stays to hear it (cl-885).
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex},
};

use axum::{
    body::{Body, to_bytes},
    extract::{FromRequestParts as _, RawPathParams, Request, State},
    http::{HeaderValue, Method, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use api::error::{Error, Kind};
use sha2::{Digest as _, Sha256};
use tracing::warn;
use rusqlite::OptionalExtension as _;

use crate::{
    api::{Api, Refusal, Refused},
    store::Answer,
};

/// What a request or an answer kept may hold; a longer answer is answered once and not kept.
const MOST: usize = 8 << 20;
/// Said on an answer given again.
const REPLAYED: &str = "idempotent-replayed";

/// The writes under each key now going: a repeat waits for the first.
static GOING: LazyLock<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> = LazyLock::new(Mutex::default);
#[derive(Clone)]
pub(super) struct CreationRetry(pub(super) std::path::PathBuf);
enum Creation { Fresh, Replay(Response), Resume(CreationRetry) }

tokio::task_local! {
    /// The project write going: its key and its ask's digest, until its first act takes them, and its answer once its route says it.
    static CLAIM: RefCell<Claim>;
}

#[derive(Default)]
struct Claim {
    /// Its key and digest, until its first act takes them.
    key: Option<(String, String)>,
    /// Its key, once taken: what an answer said in a later act is kept under.
    taken: Option<String>,
    /// What it answers, said in its act.
    answer: Option<super::db::Said>,
    /// The revision its last act left the project at.
    seq: Option<u64>,
}

/// The project's revision that has a write, in its answer: what a page is told of it at a lower one is older (cl-1704).
const REVISION: &str = "cozy-revision";

/// The act of the write going committed as revision `seq`.
pub(super) fn committed(seq: u64) {
    let _ = CLAIM.try_with(|claim| claim.borrow_mut().seq = Some(seq));
}

/// The `(key, digest)` of the active keyed write, without consuming it (so detached work can refresh
/// its kept answer once it finishes).
pub(super) fn current_key() -> Option<(String, String)> {
    CLAIM
        .try_with(|claim| claim.borrow().key.clone())
        .ok()
        .flatten()
}

#[cfg(test)]
pub(super) fn digest_for_test(method: &Method, path_and_query: &str, bytes: &[u8]) -> String {
    request_digest(method, path_and_query, bytes, false)
}

#[cfg(test)]
pub(super) async fn scoped_for_test<F: std::future::Future>(
    key: String,
    digest: String,
    fut: F,
) -> F::Output {
    let claim = Claim {
        key: Some((key, digest)),
        ..Claim::default()
    };
    CLAIM.scope(RefCell::new(claim), fut).await
}

/// The key of the write this act is of, once: it commits with the act's effect.
pub(super) fn claimed() -> Option<(String, String)> {
    CLAIM.try_with(|claim| {
        let mut claim = claim.borrow_mut();
        let key = claim.key.take();
        if let Some((key, _)) = &key {
            claim.taken = Some(key.clone());
        }
        key
    }).ok().flatten()
}

/// What this act's write answers, said in it, under its key: it commits with the act's effect, so a write that's done is never answered
/// again with less than it said, Calcifer stopped between them or not. Taken whether the act commits or not: a failed act's words go with it.
pub(super) fn answer_now() -> Option<(String, super::db::Said)> {
    CLAIM.try_with(|claim| {
        let mut claim = claim.borrow_mut();
        let answer = claim.answer.take()?;
        let key = claim.key.as_ref().map(|(key, _)| key.clone()).or_else(|| claim.taken.clone())?;
        Some((key, answer))
    }).ok().flatten()
}

/// What this write answers, as its route will say it, said inside the act that does it (cl-885). Said again in that act, by the route
/// around a helper that said it too, the last word stands.
pub(super) fn answering<T: serde::Serialize>(status: StatusCode, answer: &T) {
    let Ok(body) = serde_json::to_vec(answer) else { return };
    said(status, Box::new(move |_: u64, _: &[String]| body.clone()));
}

/// `answering` what `answer` makes of the revision and heads its act's commit leaves the project at: what a page reads and types on next.
pub(super) fn answering_at<T: serde::Serialize>(status: StatusCode, answer: impl Fn(u64, &[String]) -> T + Send + 'static) {
    said(status, Box::new(move |seq: u64, heads: &[String]| serde_json::to_vec(&answer(seq, heads)).unwrap_or_default()));
}

fn said(status: StatusCode, body: Box<dyn Fn(u64, &[String]) -> Vec<u8> + Send>) {
    let _ = CLAIM.try_with(|claim| claim.borrow_mut().answer = Some(super::db::Said { status: status.as_u16(), body }));
}

/// The project a write's route names (`{id}`), if it names one this Calcifer knows.
async fn project_of(api: &Arc<Api>, parts: &mut axum::http::request::Parts) -> Result<Option<Arc<super::Project>>, Refusal> {
    if parts.uri.path() == "/v1/projects" { return Ok(None); }
    let params = RawPathParams::from_request_parts(parts, api).await.map_err(|_| Refusal(Error::new(Kind::Validation, "project_context_required", "This isn't a valid project address.")))?;
    let Some(named) = params.iter().find(|(key, _)| *key == "id").map(|(_, value)| value.to_owned()) else { return Ok(None) };
    api.projects.get(api, &named).map(Some)
}

/// Whether such a request may wait for its run's turn on a machine, behind others' films even: it's no work that holds a project's maximum.
fn waits_for_its_run(method: &Method, path: &str) -> bool {
    path.ends_with("/runs/submit") || path.ends_with("/caption") || (method == Method::POST && (path.ends_with("/director") || path.ends_with("/enhance")))
}

/// Around every project route: a write with an `Idempotency-Key` is answered once, and again as it was. It goes on in a task of its own to
/// its answer, kept: an asker gone before it (a page's try cut off as Calcifer came back) leaves nothing half done, and the next try of the
/// same key waits for it and hears what it said.
pub(super) async fn answered(State(api): State<Arc<Api>>, mut request: Request, next: Next) -> Response {
    let mut activity=None;
    // Opening a project attaches only its admitted journal, using a bounded lease.
    // The middleware releases it before a handler waits for a worker or a stream.
    if request.uri().path()!="/v1/projects" {
        let (mut parts,body)=request.into_parts();
        let project=match project_of(&api,&mut parts).await { Ok(project)=>project,Err(refusal)=>return refusal.into_response() };
        if let Some(project)=project {
            let store=match api.projects.store(&api,&project.id).await {Ok(store)=>store,Err(error)=>return Refusal(error).into_response()};
            let root=store.execution_scope().1;
            let path = parts.uri.path();
            activity = Some(if waits_for_its_run(&parts.method, path) { api.projects.track_submit(&api, root) } else { api.projects.track_request(&api, root) });
        }
        request=Request::from_parts(parts,body);
    }
    if matches!(*request.method(), Method::GET | Method::HEAD | Method::OPTIONS) {
        return next.run(request).await;
    }
    // Generic invocation already has its canonical journal key.
    if request.uri().path().ends_with("/runs/submit") {
        return next.run(request).await;
    }
    let key = request.headers().get("idempotency-key").and_then(|v| v.to_str().ok()).map(str::trim).filter(|k| !k.is_empty()).map(str::to_owned);
    let Some(key) = key else { return next.run(request).await };
    match tokio::spawn(crate::api::carry_ignored(async move { let _activity = activity; keyed(api, key, request, next).await })).await {
        Ok(response) => response,
        Err(error) => Refusal(Error::new(Kind::Internal, "write_failed", format!("Saving changes failed unexpectedly: {error}"))).into_response(),
    }
}

/// `request`, a write under `key`: answered once, and again as it was.
async fn keyed(api: Arc<Api>, key: String, request: Request, next: Next) -> Response {
    let (mut parts, body) = request.into_parts();
    let Ok(bytes) = to_bytes(body, MOST).await else {
        return Refusal(Error::new(Kind::Validation, "body_too_large", format!("A write can be at most {MOST} bytes."))).into_response();
    };
    let receipt = parts.method == Method::POST && is_render_actions_path(parts.uri.path());
    if key.starts_with("render:") != receipt {
        return Refusal(Error::new(Kind::Usage, "render_action_key", "The render: prefix is reserved for render actions.")).into_response();
    }
    let digest = request_digest(&parts.method, parts.uri.path_and_query().map_or("", |p| p.as_str()), &bytes, receipt);
    let one = Arc::clone(GOING.lock().unwrap_or_else(|e| e.into_inner()).entry(key.clone()).or_default());
    let held = one.lock().await;
    let project = match project_of(&api, &mut parts).await { Ok(project) => project, Err(refusal) => return refusal.into_response() };
    let response = match &project {
        Some(project) => {
            let folder = &project.folder;
            let mut seq = None;
            let mut response = match folder.keyed(&key) {
                Err(error) => return Refusal(error).into_response(),
                Ok(Some(kept)) if kept.digest != digest => conflict(&key),
                Ok(Some(kept)) => match folder.settled() {
                    Ok(()) => {
                        let answer = if parts.method == Method::POST && is_director_send_path(parts.uri.path()) {
                            super::director_chat::refresh_keyed_replay(project, kept.answer.as_ref())
                                .or(kept.answer)
                        } else {
                            kept.answer
                        };
                        replay(answer)
                    }
                    Err(error) => Refusal(error).into_response(),
                },
                Ok(None) => {
                    let request = Request::from_parts(parts, Body::from(bytes));
                    let claim = Claim { key: Some((key.clone(), digest.clone())), ..Claim::default() };
                    // Where the canvas stands is said anew at each move: no answer of it is kept, so none waits on the disk.
                    let view = is_project_part(request.uri().path(), "view");
                    let response = CLAIM.scope(RefCell::new(claim), async {
                        let response = next.run(request).await;
                        seq = CLAIM.with(|claim| claim.borrow().seq);
                        response
                    }).await;
                    if view { response } else { keep_here(folder, &key, digest, response).await }
                }
            };
            // Said again, or with nothing to commit: the project as it is has it.
            response.headers_mut().insert(REVISION, HeaderValue::from(seq.unwrap_or_else(|| folder.seq())));
            response
        }
        None => {
            // Creation has no project yet. Its effect/response belongs only to the
            // created project; recovery-secret responses are never cached.
            match creation(&api,&bytes,&key,&digest).await {
                Ok(Creation::Replay(response))=>return response,
                Ok(Creation::Resume(retry))=>{parts.extensions.insert(retry);},
                Ok(Creation::Fresh)=>{},
                Err(refusal)=>return refusal.into_response(),
            }
            let request = Request::from_parts(parts, Body::from(bytes));
            let claim = Claim { key: Some((key.clone(), digest.clone())), ..Claim::default() };
            let response = CLAIM.scope(RefCell::new(claim), next.run(request)).await;
            keep_created(&api, &key, digest, response).await
        }
    };
    drop(held);
    let mut going = GOING.lock().unwrap_or_else(|e| e.into_inner());
    if Arc::strong_count(&one) == 2 {
        going.remove(&key);
    }
    response
}

/// Resolve creation retry identity only inside the requested folder (cl-980: a create names its folder, so there's no `_2` to look in).
/// A locked/unavailable candidate or incomplete stage is not permission to make another.
async fn creation(api:&Arc<Api>,bytes:&[u8],key:&str,digest:&str)->Result<Creation,Refusal> {
    let ask:api::calcifer::project::Open=crate::api::parse(bytes)?;
    if !ask.unencrypted || !ask.path.is_absolute() {return Ok(Creation::Fresh);}
    let pending=||Refusal(Error::new(Kind::Conflict,"project_creation_pending","Cozy can't answer this retry until the original project, or the folder it was being made in, is back."));
    let path=ask.path;
    if path.try_exists().map_err(|_|pending())? {
        if path.join(format!("{}.new",super::db::DB)).try_exists().map_err(|_|pending())? {return Err(pending());}
        if path.join(super::db::DB).try_exists().map_err(|_|pending())? || path.join(project_vault::KEYBAG_FILE).try_exists().map_err(|_|pending())? {
            let store=api.projects.store(api,&path.to_string_lossy()).await.map_err(Refusal)?;
            let found=store.read(|conn|Ok(conn.query_row("SELECT digest FROM request_keys WHERE key=?1",[key],|row|row.get::<_,String>(0)).optional()?))?;
            if let Some(found)=found {
                if found!=digest {return Err(Refusal(Error::new(Kind::Conflict,"idempotency_conflict","This Idempotency-Key was already used to make a different project.")));}
                if let Some(answer)=store.answer(key)? {return Ok(Creation::Replay(replay(Some((answer.status,answer.content_type,answer.body)))));}
                return Ok(Creation::Resume(CreationRetry(path)));
            }
        }
    }
    Ok(Creation::Fresh)
}

fn conflict(key: &str) -> Response {
    Refusal(Error::new(Kind::Conflict, "idempotency_conflict", format!("Idempotency-Key {key} was already used for a different write."))).into_response()
}

/// A project write's answer, kept on its key's row: when it succeeded, or when its effect committed under the key whatever it answered.
async fn keep_here(folder: &super::Folder, key: &str, digest: String, response: Response) -> Response {
    // Its effect may have committed, and only its flush failed: what its act said stands, and is answered once that is on the disk.
    if response.extensions().get::<Refused>().is_some_and(|refused| refused.0 == super::folder::DISK_FAILED) {
        return response;
    }
    let recorded = match folder.keyed(key) {
        Ok(recorded) => recorded,
        Err(error) => return Refusal(error).into_response(),
    };
    if key.starts_with("render:") {
        // The transaction's membership is definitive, even if a later
        // snapshot of the live board has already lost these jobs.
        return match recorded.and_then(|kept| kept.answer) {
            Some(answer) => {
                let mut canonical = replay(Some(answer));
                canonical.headers_mut().remove(REPLAYED);
                canonical
            }
            None if !response.status().is_success() => response,
            None => Refusal(Error::new(
                Kind::Unavailable,
                "render_receipt_unavailable",
                "The render could not be confirmed. Inspect the project before submitting more.",
            ))
            .into_response(),
        };
    }
    let committed = recorded.is_some();
    let said = recorded.and_then(|kept| kept.answer);
    if !response.status().is_success() && !committed {
        return response;
    }
    let (parts, body) = response.into_parts();
    let bytes = match to_bytes(body, usize::MAX).await {
        Ok(bytes) => bytes,
        Err(e) => return Refusal(Error::new(Kind::Internal, "answer_unread", format!("Idempotency-Key {key}: {e}"))).into_response(),
    };
    let content_type = parts.headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
    match bytes.len() <= MOST {
        // Its act kept these words with its effect (`answering`).
        true if said.is_some_and(|(status, kind, body)| status == parts.status.as_u16() && kind == content_type && body == bytes) => {}
        true => {
            if let Err(e) = folder.keep_answer(key, &digest, parts.status.as_u16(), &content_type, &bytes) {
                warn!("a project: what a request answered isn't kept: {}", e.code);
            }
        }
        false => warn!("a project: a request's answer is longer than {MOST} bytes and isn't kept"),
    }
    Response::from_parts(parts, Body::from(bytes))
}

async fn keep_created(api: &Arc<Api>, key: &str, digest: String, response: Response) -> Response {
    if !response.status().is_success() { return response; }
    let (parts, body) = response.into_parts();
    let bytes = match to_bytes(body, MOST).await {
        Ok(bytes) => bytes,
        Err(_) => return Refusal(Error::new(Kind::Internal, "answer_unread", "Could not read the saved result for this request.")).into_response(),
    };
    if let Ok(opened) = serde_json::from_slice::<api::calcifer::project::Opened>(&bytes)
        && opened.recovery_secret.is_none()
    {
        let content_type = parts.headers.get(header::CONTENT_TYPE).and_then(|value| value.to_str().ok()).unwrap_or_default().to_owned();
        if let Ok(store) = api.projects.store(api, &opened.id).await {
            let answer = Answer { digest, status: parts.status.as_u16(), content_type, body: bytes.to_vec() };
            let _ = store.keep_answer(key, &answer);
        }
    }
    Response::from_parts(parts, Body::from(bytes))
}

fn is_render_actions_path(path: &str) -> bool {
    is_project_part(path, "render-actions")
}

fn is_director_send_path(path: &str) -> bool {
    let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
    matches!(parts.as_slice(), ["v1", "projects", id, "assets", name, "director"] if !id.is_empty() && !name.is_empty())
}

/// Whether `path` is `part` of a project itself, not of a box or a take of it, which can have any name.
fn is_project_part(path: &str, part: &str) -> bool {
    let Some(rest) = path.strip_prefix("/v1/projects/") else {
        return false;
    };
    let Some((id, tail)) = rest.split_once('/') else {
        return false;
    };
    !id.is_empty() && tail == part
}

fn request_digest(method: &Method, path_and_query: &str, bytes: &[u8], receipt: bool) -> String {
    let mut hasher = Sha256::new();
    hasher.update(method.as_str());
    hasher.update(b" ");
    hasher.update(path_and_query);
    hasher.update(b"\n");
    if receipt && let Ok(mut runs) = serde_json::from_slice::<api::calcifer::project::Runs>(bytes) {
        runs.agreed = None;
        if let Ok(normalized) = serde_json::to_vec(&runs) {
            hasher.update(&normalized);
            return hex::encode(hasher.finalize());
        }
    }
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn replay(kept: Option<(u16, String, Vec<u8>)>) -> Response {
    let (status, content_type, body) = kept.unwrap_or_else(|| (200, "application/json".to_owned(), b"{}".to_vec()));
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    let headers = response.headers_mut();
    if let Ok(value) = HeaderValue::from_str(&content_type) {
        headers.insert(header::CONTENT_TYPE, value);
    }
    headers.insert(REPLAYED, HeaderValue::from_static("true"));
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_waits_for_a_machine_s_turn_is_no_work_of_its_own() {
        let waits = |method: Method, path: &str| waits_for_its_run(&method, &format!("/v1/projects/film{path}"));
        assert!(waits(Method::POST, "/assets/Shot/enhance") && waits(Method::POST, "/runs/submit"));
        assert!(!waits(Method::DELETE, "/assets/Shot/enhance") && !waits(Method::PATCH, "/assets/Shot"));
    }

    #[test]
    fn render_actions_path_matches_only_project_collection_route() {
        assert!(is_render_actions_path("/v1/projects/proj-1/render-actions"));
        assert!(is_render_actions_path("/v1/projects/%2Ftmp%2Fcut/render-actions"));
        assert!(!is_render_actions_path("/v1/projects//render-actions"));
        assert!(!is_render_actions_path("/v1/projects/proj-1/assets/render-actions"));
        assert!(!is_render_actions_path("/v1/projects/proj-1/render-actions/cut1"));
        assert!(!is_render_actions_path("/v1/render-actions"));
        assert!(is_project_part("/v1/projects/proj-1/view", "view"));
        assert!(!is_project_part("/v1/projects/proj-1/assets/view", "view"));
    }

    #[test]
    fn render_action_digest_ignores_live_rental_agreed_price_shift() {
        let path = "/v1/projects/proj-1/render-actions";
        let first = serde_json::to_vec(&serde_json::json!({
            "names": ["shot_1"],
            "n": 1,
            "on": ["new:rtx5090"],
            "agreed": { "usd_micros_per_hour": 500_000 }
        }))
        .unwrap();
        let shifted = serde_json::to_vec(&serde_json::json!({
            "names": ["shot_1"],
            "n": 1,
            "on": ["new:rtx5090"],
            "agreed": { "usd_micros_per_hour": 650_000 }
        }))
        .unwrap();
        let unquoted = serde_json::to_vec(&serde_json::json!({
            "names": ["shot_1"],
            "n": 1,
            "on": ["new:rtx5090"]
        }))
        .unwrap();
        let different_target = serde_json::to_vec(&serde_json::json!({
            "names": ["shot_2"],
            "n": 1,
            "on": ["new:rtx5090"]
        }))
        .unwrap();
        let d1 = request_digest(&Method::POST, path, &first, true);
        let d2 = request_digest(&Method::POST, path, &shifted, true);
        let d3 = request_digest(&Method::POST, path, &unquoted, true);
        let d4 = request_digest(&Method::POST, path, &different_target, true);
        assert_eq!(d1, d2);
        assert_eq!(d1, d3);
        assert_ne!(d1, d4);
    }

    /// An answer its act kept with its effect isn't written, and waited for, again; another one is.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_answer_its_act_kept_is_written_once() {
        let dir = tempfile::tempdir().unwrap();
        super::super::db::create(&dir.path().join(super::super::db::DB), &Default::default(), &[], &[]).unwrap();
        let folder = super::super::Folder::at(dir.path());
        folder.keep_answer("key", "asked", 200, "application/json", b"{}").unwrap();
        let kept = folder.durable().sync_count();
        let answers = |body: &'static str| ([(header::CONTENT_TYPE, "application/json")], body).into_response();
        keep_here(&folder, "key", "asked".into(), answers("{}")).await;
        assert_eq!(folder.durable().sync_count(), kept);
        keep_here(&folder, "key", "asked".into(), answers("[]")).await;
        assert!(folder.durable().sync_count() > kept);
        assert_eq!(folder.keyed("key").unwrap().unwrap().answer.unwrap().2, b"[]");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_preserves_keyed_claim_task_local() {
        let claim = RefCell::new(Claim {
            key: Some(("reclaim-key-1".to_owned(), "digest-1".to_owned())),
            taken: None,
            answer: None,
            seq: None,
        });
        let (claimed_key, recorded) = CLAIM
            .scope(claim, async {
                super::super::blocking(|| {
                    let claimed = claimed();
                    answering(StatusCode::OK, &serde_json::json!({"deleted": true}));
                    let answer = answer_now();
                    (claimed, answer)
                })
            })
            .await;
        assert_eq!(claimed_key, Some(("reclaim-key-1".to_owned(), "digest-1".to_owned())));
        let (key, said) = recorded.expect("keyed::answering must remain active inside blocking()");
        assert_eq!(key, "reclaim-key-1");
        assert_eq!(said.status, StatusCode::OK.as_u16());
        assert_eq!((said.body)(0, &[]), br#"{"deleted":true}"#);
    }
}
