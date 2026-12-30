//! Tensorhub's client: the routes cozy calls, written against the Hub's `api/openapi.yaml` (tensorhub's
//! contract; `scripts/hub-routes.sh` holds every route here to it), with the credentials every cozy
//! process speaks as: a user's device-key login and Bearer, a pod's requests signed by its machine's leaf key, a machine's
//! workload grant (`workload`). Bulk bytes
//! (presigned GET/PUT) are not here: TensorFS moves them.
pub mod cards;
mod client;
pub mod datasets;
mod device;
pub mod release;
pub mod types;
pub mod workload;

use crate::error::{Error as Refusal, Kind};
use serde_json::Value;

pub use client::{Client, Credential, WorkerSigner, worker_message};
pub use device::{Bearer, DeviceKey, DeviceKeyFile, Enrollment, LEGACY_KEY_HINT, UserSession};
pub use types::{
    DiscoverModel, DiscoverResponse, ModelExpert, ModelExpertPrompting, ModelExpertRecommended,
};

/// What every Hub call goes over: cozy's one outbound client (`tensorfs::fetch::http`; 5 s to connect) with cozy's own
/// version as the User-Agent (`cozy/0.26.0-dev+g1a2b3c4d`, not TensorFS's), by which a Hub can refuse a cozy too old for it,
/// no redirects, and a call that receives nothing for 30 s fails. `ca_der` is a private Hub's CA. Clones share one pool.
pub fn http(ca_der: Option<&[u8]>) -> Result<reqwest::Client, String> {
    let extra: Vec<&[u8]> = ca_der.into_iter().collect();
    let builder = tensorfs::fetch::http(&extra).map_err(|e| format!("the Hub's TLS: {}", e.detail))?;
    builder
        .user_agent(format!("cozy/{}", crate::version()))
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(tensorfs::fetch::checked_dns())
        .read_timeout(tensorfs::fetch::STALL)
        .build()
        .map_err(|e| format!("the Hub's TLS: {e}"))
}

/// Bulk object-storage transfer client (presigned PUT/GET): identical TLS roots, User-Agent,
/// checked DNS, and no-redirect policy as [`http`], without a short whole-request `read_timeout`
/// so multi-GB dataset uploads and downloads never abort at 30 s.
pub fn bulk_http(ca_der: Option<&[u8]>) -> Result<reqwest::Client, String> {
    let extra: Vec<&[u8]> = ca_der.into_iter().collect();
    let builder = tensorfs::fetch::http(&extra).map_err(|e| format!("the Hub's TLS: {}", e.detail))?;
    builder
        .user_agent(format!("cozy/{}", crate::version()))
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(tensorfs::fetch::checked_dns())
        .build()
        .map_err(|e| format!("the Hub's TLS: {e}"))
}

/// A refused or failed call. `Hub` carries the Hub's own typed refusal verbatim.
#[derive(Debug, thiserror::Error, serde::Serialize, serde::Deserialize)]
pub enum Error {
    #[error("{code}: {message}")]
    Hub {
        status: u16,
        code: String,
        message: String,
        remedy: String,
        /// The answer's `Retry-After`, in seconds.
        #[serde(default)]
        retry_after_s: Option<u64>,
        /// The envelope's `metadata`: the refusal's details, verbatim.
        #[serde(default)]
        metadata: Option<Value>,
    },
    #[error("Tensorhub: {0}")]
    Call(String),
    /// No connection came about: this computer may have no network. The Hub heard nothing.
    #[error("Tensorhub: {0}")]
    Unreached(String),
    /// The call's credential could not be had (a login refused, a key missing or unusable);
    /// nothing was sent.
    #[error("{0}")]
    Credential(String),
    #[error("an unusable answer: {0}")]
    Answer(String),
}

const OFFLINE: &str = "Cozy couldn't reach the Hub. Check this computer's internet connection, or the Hub may be down; try again.";

impl Error {
    /// Whether asking again may be answered: no answer (no connection, a name that doesn't resolve, 30 s of silence), a
    /// timeout (408), rate limit (429) or server failure (5xx but 501 and 505). A refusal, of the credential too, a
    /// certificate that isn't trusted and an answer that can't be read are final. Every call here is safe to ask again:
    /// a read, a write that sets what it names (an edit, a yank, a publish of one release, a worker's report), or
    /// `POST /v1/rentals`, which goes under an idempotency key.
    pub fn retry(&self) -> bool {
        match self {
            Self::Call(_) | Self::Unreached(_) => true,
            Self::Hub { status, .. } => Kind::of_http(*status) == Kind::Unavailable,
            _ => false,
        }
    }

    /// How long the answer said to wait before asking again.
    pub fn stated_wait(&self) -> Option<std::time::Duration> {
        match self {
            Self::Hub { retry_after_s, .. } => retry_after_s.map(std::time::Duration::from_secs),
            _ => None,
        }
    }

    /// The one reading of a failed call as cozy's refusal: the Hub's code (also the cause),
    /// message and remedy, classed by status, `Unavailable` exactly when [`Error::retry`]. A
    /// refused credential (a login refused, a key missing, unusable or revoked, a 401) is
    /// `hub_credential`, with `login` next.
    pub fn refusal(self, login: impl FnOnce() -> String) -> Refusal {
        let (error, remedy) = match self {
            Self::Hub {
                status: 401,
                code,
                message,
                remedy,
                ..
            } => (
                Refusal::credential("hub_credential", message)
                    .cause(code)
                    .next(login()),
                remedy,
            ),
            Self::Hub {
                status,
                code,
                message,
                remedy,
                retry_after_s,
                metadata,
            } => (
                Refusal::new(Kind::of_http(status), code.clone(), message)
                    .cause(code)
                    .with_retry_after_s(retry_after_s)
                    .with_metadata(metadata)
                    .with_status((status == 429).then_some(status)),
                remedy,
            ),
            Self::Unreached(message) => (Refusal::unavailable("hub_unreachable", message), OFFLINE.into()),
            Self::Call(message) => {
                // A timeout is the Hub keeping quiet; only what never connected says anything of this computer.
                let (code, remedy) = match message.contains("timed out") {
                    true => ("hub_slow", "The Hub took too long to answer. It may be busy or down; try again."),
                    false => ("hub_unreachable", OFFLINE),
                };
                (Refusal::unavailable(code, message), remedy.into())
            }
            Self::Credential(message) => (
                Refusal::credential("hub_credential", message).next(login()),
                String::new(),
            ),
            Self::Answer(message) => (Refusal::internal("hub_answer", message), String::new()),
        };
        match remedy.is_empty() {
            true => error,
            false => error.remedy(remedy),
        }
    }

    /// A call that got no answer, in a person's words: where it went and the innermost cause
    /// (`dns error: …`, `Connection refused`), not reqwest's "error sending request for url (…)".
    pub(crate) fn unanswered(error: &reqwest::Error) -> Self {
        let mut walk: Option<&(dyn std::error::Error + 'static)> = Some(error);
        while let Some(source) = walk {
            if let Some(refusal) = source.downcast_ref::<tensorfs::err::Refusal>()
                && refusal.code == tensorfs::err::Code::SOURCE_NOT_ALLOWED
            {
                return Self::Answer(refusal.detail.clone());
            }
            walk = source.source();
        }
        let mut cause: &dyn std::error::Error = error;
        while let Some(next) = cause.source() {
            cause = next;
        }
        // Asking again meets the same certificate.
        if cause.to_string().contains("certificate") {
            let origin = error.url().map_or_else(|| "the Hub".to_owned(), |url| url.origin().ascii_serialization());
            return Self::Answer(format!("Cozy doesn't trust {origin}'s certificate: {cause}"));
        }
        let why = match error.url() {
            Some(url) => format!(
                "Couldn't reach {}: {cause}",
                url.origin().ascii_serialization()
            ),
            None => format!("Couldn't reach the Hub: {cause}"),
        };
        match error.is_connect() {
            true => Self::Unreached(why),
            false => Self::Call(why),
        }
    }

    /// An error answer: the Hub's envelope (`{"error": {code, message, remedy}}`) or OAuth's
    /// (`{"error": code, "error_description": …}`), its missing fields made whole; anything else
    /// (a proxy's page, an empty body) is `http_<status>` with the start of what came back.
    async fn refused(response: reqwest::Response) -> Self {
        Self::refused_with_server_time(response).await.0
    }

    pub(crate) async fn refused_with_server_time(
        response: reqwest::Response,
    ) -> (Self, ParsedServerTime) {
        let status = response.status();
        let retry_after_s = (response.headers().get(reqwest::header::RETRY_AFTER))
            .and_then(|value| value.to_str().ok()?.trim().parse().ok());
        let date_header = response.headers().get(reqwest::header::DATE).cloned();
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(e) => return (Self::unanswered(&e), ParsedServerTime::Missing),
        };
        let said: Value = serde_json::from_slice(&body).unwrap_or_default();
        let server_time = extract_server_time(date_header.as_ref(), &said);
        let text = |value: &Value| value.as_str().map(str::to_owned);
        let (code, message, remedy) = match &said["error"] {
            Value::String(code) => (
                Some(code.clone()),
                Some(text(&said["error_description"]).unwrap_or_default()),
                None,
            ),
            error @ Value::Object(_) => (
                text(&error["code"]),
                text(&error["message"]),
                text(&error["remedy"]),
            ),
            _ => {
                let start: String = String::from_utf8_lossy(&body)
                    .trim()
                    .chars()
                    .take(256)
                    .collect();
                (None, Some(start).filter(|s| !s.is_empty()), None)
            }
        };
        (
            Self::Hub {
                status: status.as_u16(),
                code: code.unwrap_or_else(|| format!("http_{}", status.as_u16())),
                message: message.unwrap_or_else(|| status.to_string()),
                remedy: remedy.unwrap_or_default(),
                retry_after_s,
                metadata: Some(said["error"]["metadata"].clone()).filter(|m| m.is_object()),
            },
            server_time,
        )
    }
}

/// Minimum plausible Hub Unix timestamp in seconds (2023-11-14T22:13:20Z).
pub(crate) const MIN_VALID_SERVER_UNIX_S: i64 = 1_700_000_000;
/// Maximum plausible Hub Unix timestamp in seconds (2100-01-01T00:00:00Z).
pub(crate) const MAX_VALID_SERVER_UNIX_S: i64 = 4_102_444_800;

/// Where the Hub's clock reading came from on a `worker.clock_skew` refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ServerTimeSource {
    Body,
    DateHeader,
}

/// Outcome of reading the Hub's timestamp from a `worker.clock_skew` response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParsedServerTime {
    /// Plausible Unix seconds and which wire field carried it.
    Valid(i64, ServerTimeSource),
    /// A `server_time` JSON field or HTTP `Date` header was present, but malformed or out of range.
    Invalid,
    /// Neither `server_time` nor HTTP `Date` was present.
    Missing,
}

fn valid_server_unix(unix_s: i64) -> bool {
    (MIN_VALID_SERVER_UNIX_S..=MAX_VALID_SERVER_UNIX_S).contains(&unix_s)
}

fn extract_server_time(
    date_header: Option<&reqwest::header::HeaderValue>,
    said: &Value,
) -> ParsedServerTime {
    if let Some(raw) = said
        .get("error")
        .and_then(Value::as_object)
        .and_then(|err| err.get("server_time"))
        .filter(|value| !value.is_null())
    {
        return match raw.as_i64().filter(|&ts| valid_server_unix(ts)) {
            Some(ts) => ParsedServerTime::Valid(ts, ServerTimeSource::Body),
            None => ParsedServerTime::Invalid,
        };
    }
    let Some(header) = date_header else {
        return ParsedServerTime::Missing;
    };
    let parsed = header
        .to_str()
        .ok()
        .and_then(crate::hub::workload::parse_http_date)
        .map(|ts| ts.as_second())
        .filter(|&ts| valid_server_unix(ts));
    match parsed {
        Some(ts) => ParsedServerTime::Valid(ts, ServerTimeSource::DateHeader),
        None => ParsedServerTime::Invalid,
    }
}
