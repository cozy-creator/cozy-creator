use std::sync::Arc;

use crate::failure::{Failure, Kind, Result};
pub use crate::fetch::token::HeaderMap;
pub use crate::fetch::Boxed;

/// A request about to be sent: method, URL, headers and the body's hex SHA-256 when known.
pub struct Request<'a> {
    pub method: &'a str,
    pub url: &'a str,
    pub headers: &'a [(String, String)],
    pub payload: Option<&'a str>,
}

/// What authorizes requests: the headers for each one, and whether an answer earns a retry.
pub trait TokenProvider: Send + Sync {
    fn headers<'a>(&'a self, request: &'a Request<'a>) -> Boxed<'a, Result<Vec<(String, String)>>>;
    fn retry(&self, _sent: &Request<'_>, _status: u16, _headers: &HeaderMap) -> Result<bool> {
        Ok(false)
    }
}

/// A provider that sends `Authorization: Bearer <token>`.
pub fn bearer(token: impl Into<String>) -> Arc<dyn TokenProvider> {
    Arc::new(Bearer(token.into()))
}

struct Bearer(String);
impl TokenProvider for Bearer {
    fn headers<'a>(&'a self, _request: &'a Request<'a>) -> Boxed<'a, Result<Vec<(String, String)>>> {
        Box::pin(async move { Ok(vec![("authorization".into(), format!("Bearer {}", self.0))]) })
    }
}

#[doc(hidden)]
pub struct NativeProvider(pub Arc<dyn TokenProvider>);

fn request<'a>(native: &crate::fetch::token::Request<'a>) -> Request<'a> {
    Request {
        method: native.method,
        url: native.url,
        headers: native.headers,
        payload: native.payload,
    }
}

fn native_error(error: Failure) -> crate::err::Refusal {
    use crate::err::Code;
    let code = match error.kind {
        Kind::Invalid => Code::KEY_GRAMMAR,
        Kind::Format => Code::UNKNOWN_FORMAT,
        Kind::NotFound => Code::REF_NOT_FOUND,
        Kind::Integrity => Code::OBJECT_CORRUPT,
        Kind::UnknownScheme => Code::UNKNOWN_ENCODING,
        Kind::Decode => Code::ENCODING_MISMATCH,
        Kind::Io => Code::IO_FAILED,
        Kind::Full | Kind::DeviceMemory => Code::CAPACITY_EXHAUSTED,
        Kind::Network => Code::TRANSFER_FAILED,
        Kind::Denied => Code::CREDENTIAL_REQUIRED,
        Kind::Unsupported => Code::ADAPTER_TARGET_UNSUPPORTED,
        Kind::Conflict => Code::REPOSITORY_CONFLICT,
    };
    crate::err::Refusal {
        code,
        detail: error.detail,
    }
}

/// Keep the public diagnostic verbatim across the private transport adapter.
/// The shared legacy conversion supplies the family, but its presentation-only
/// code prefix must not become part of a consumer's original callback detail.
#[doc(hidden)]
pub fn from_native(error: crate::err::Refusal) -> Failure {
    let detail = error.detail.clone();
    Failure {
        detail,
        ..Failure::from(error)
    }
}

impl crate::fetch::TokenProvider for NativeProvider {
    fn headers<'a>(
        &'a self,
        native: &'a crate::fetch::token::Request<'a>,
    ) -> Boxed<'a, crate::err::Result<Vec<(String, String)>>> {
        Box::pin(async move { self.0.headers(&request(native)).await.map_err(native_error) })
    }
    fn retry(
        &self,
        sent: &crate::fetch::token::Request<'_>,
        status: u16,
        headers: &HeaderMap,
    ) -> crate::err::Result<bool> {
        self.0
            .retry(&request(sent), status, headers)
            .map_err(native_error)
    }
}
