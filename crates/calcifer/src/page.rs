//! The app's page (`web/app`), embedded by `build.rs`, on Calcifer's own port. It holds no secret, so it's below the
//! guard and outside `admit`. Client routes serve the same page so direct navigation and reload work.
mod development;
pub(crate) use development::HMR_PATH;
use std::sync::Arc;

use axum::{
    Router,
    body::Body,
    extract::{Path, Request, State},
    http::{HeaderValue, header},
    response::{IntoResponse, Response},
    routing::get,
};
use api::error::{Error, Kind};

use crate::{
    api::{Api, Refusal, refuse},
    files::IMMUTABLE,
};

include!(concat!(env!("OUT_DIR"), "/page_files.rs"));

/// This origin's, and what's in memory. Script in this origin is code execution as you, so nothing else runs here. Uploads hash in
/// WebAssembly, which `'wasm-unsafe-eval'` allows without allowing `eval`.
pub(crate) const POLICY: &str = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

pub(crate) fn routes() -> Router<Arc<Api>> {
    Router::new()
        .route("/", get(index))
        .route("/__cozy_hmr", get(development::upgrade))
        .route("/assets/{file}", get(asset))
}

/// The notices of everything Cozy ships, which `scripts/notices.sh` puts beside the page.
pub fn notices() -> Option<&'static str> {
    let (_, text, _) = FILES.iter().find(|(name, ..)| *name == "assets/NOTICES.txt")?;
    std::str::from_utf8(text).ok()
}

fn not_built() -> Refusal {
    let error = Error::new(Kind::Unavailable, "page_not_built", "This cozy was built without its web page.")
        .remedy("cd web/app && pnpm install --frozen-lockfile && pnpm build, then build cozy again");
    Refusal(error)
}

fn answer(body: &'static [u8], media_type: &'static str) -> Response {
    let headers = [
        (header::CONTENT_TYPE, media_type),
        (header::CONTENT_SECURITY_POLICY, POLICY),
        (header::REFERRER_POLICY, "no-referrer"),
    ];
    (headers, body).into_response()
}

fn answer_head(len: usize, media_type: &'static str) -> Response {
    let headers = [
        (header::CONTENT_TYPE, HeaderValue::from_static(media_type)),
        (header::CONTENT_LENGTH, HeaderValue::from(len as u64)),
        (header::CONTENT_SECURITY_POLICY, HeaderValue::from_static(POLICY)),
        (header::REFERRER_POLICY, HeaderValue::from_static("no-referrer")),
    ];
    (headers, Body::empty()).into_response()
}

async fn index(State(api): State<Arc<Api>>, request: Request) -> Result<Response, Refusal> {
    let is_head = *request.method() == axum::http::Method::HEAD;
    let built = FILES.iter().find(|(name, ..)| *name == "index.html");
    if let Some(address) = api.development_web.get() {
        // Vite not answering: the page built into this cozy stands in, said once (cl-1087; Paul 11-16).
        match development::http(&api, *address, request, true).await {
            Err(refusal) if development::down(&refusal) && built.is_some() => development::fell_back(*address),
            answered => {
                if answered.is_ok() {
                    development::answered();
                }
                return answered;
            }
        }
    }
    let (_, body, media_type) = built.ok_or_else(not_built)?;
    Ok(if is_head { answer_head(body.len(), media_type) } else { answer(body, media_type) })
}

/// One of the page's files: the built page's when this cozy holds it (the built page standing in for Vite, cl-1087), else
/// in dev mode Vite's.
async fn asset(State(api): State<Arc<Api>>, Path(file): Path<String>, request: Request) -> Result<Response, Refusal> {
    let name = format!("assets/{file}");
    let found = FILES.iter().find(|(known, ..)| *known == name);
    if let (None, Some(address)) = (found, api.development_web.get()) {
        return development::http(&api, *address, request, false).await;
    }
    if FILES.is_empty() {
        return Err(not_built());
    }
    let (_, body, media_type) = found.ok_or_else(|| refuse(Kind::NotFound, "asset_not_found", format!("The page has no {name}.")))?;
    let mut response = answer(body, media_type);
    if hashed(&file) {
        response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static(IMMUTABLE));
    }
    Ok(response)
}

/// Vite's names end in `-` and eight characters of the content's hash. The icons and `NOTICES.txt` keep theirs from build to build.
fn hashed(file: &str) -> bool {
    file.rsplit_once('.').and_then(|(stem, _)| stem.len().checked_sub(9).and_then(|at| stem.as_bytes().get(at))) == Some(&b'-')
}

#[test]
fn only_files_with_a_hash_in_their_name_are_kept() {
    assert!(["index-BKk1t_9D.js", "rolldown-runtime-Q-pX0aZ1.js"].into_iter().all(hashed));
    assert!(!["NOTICES.txt", "favicon-16x16.png", "apple-touch-icon.png"].into_iter().any(hashed));
}

/// Non-`/v1` GET/HEAD routes outside `/assets/*` serve the SPA shell (`index.html`), so the page's router is the
/// single source of client routes (including `/datasets` and `/datasets/<org>/<name>`). In dev mode, Vite resource
/// paths still forward to the configured Vite backend. Every API path stays local.
pub(crate) async fn fallback(State(api): State<Arc<Api>>, request: Request) -> Response {
    let is_page = !request.uri().path().starts_with("/v1")
        && !request.uri().path().starts_with("/assets/")
        && matches!(*request.method(), axum::http::Method::GET | axum::http::Method::HEAD);
    if is_page {
        if let Some(address) = api.development_web.get() {
            if development::resource(request.uri().path()) {
                return match development::http(&api, *address, request, false).await {
                    Ok(response) => response,
                    Err(error) => error.into_response(),
                };
            }
        }
        return match index(State(api), request).await {
            Ok(response) => response,
            Err(error) => error.into_response(),
        };
    }
    crate::api::unknown_route(request.method().clone(), request.uri().clone()).await.into_response()
}
