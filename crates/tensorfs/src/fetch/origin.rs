//! Where objects come from. An origin says where its objects can be read (`locate`); the Fetcher
//! downloads, verifies and admits them.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use super::token::TokenProvider;
use crate::err::Result;
use crate::format::ObjectRef;

/// What an async method of a `dyn` trait returns: `async fn` in a trait object is boxed by hand.
pub type Boxed<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A source of objects: it says where each can be read.
pub trait Origin: Send + Sync {
    /// Where each of `objects` can be read, in order. The Fetcher asks once per object as it
    /// starts it; an origin whose answer costs a round trip batches and caches.
    fn locate<'a>(&'a self, objects: &'a [ObjectRef]) -> Boxed<'a, Result<Vec<Location>>>;

    /// Storage refused `url`, a bearer URL `locate` gave for `object` (its grant ran out): whether
    /// `locate` now gives another.
    fn renew<'a>(&'a self, object: &'a ObjectRef, url: &'a str) -> Boxed<'a, Result<bool>> {
        let _ = (object, url);
        Box::pin(async { Ok(false) })
    }

    /// What one ask of the origin lists for the download it serves (a Hub's grant: the commit it
    /// resolved and every object, in order): None when it locates each object itself.
    fn listing(&self) -> Boxed<'_, Result<Option<Arc<super::grant::Listing>>>> {
        Box::pin(async { Ok(None) })
    }
}

/// Where one object can be read.
#[derive(Clone)]
pub enum Location {
    /// An HTTP(S) GET, with the headers it needs. `public` carries the origin's explicit per-object
    /// publicity answer (e.g. a Hub fetch grant's `public` flag, tfs-309); when `None`, shared
    /// volume write-back is decided by the HTTP response's `Cache-Control: public`.
    Url { url: String, headers: Vec<(String, String)>, public: Option<bool> },
    /// A provider presents each GET afresh, including same-origin redirects and restarts.
    /// Shared volume write-back is decided by the origin response's `Cache-Control: public` (tfs-309).
    Authenticated {
        url: String,
        provider: Arc<dyn TokenProvider>,
    },
    /// A file on a mounted volume or local directory origin.
    File(PathBuf),
}

pub(crate) struct HttpLocation<'a> {
    pub url: &'a str,
    pub headers: &'a [(String, String)],
    pub provider: Option<&'a dyn TokenProvider>,
    pub public: Option<bool>,
}

impl Location {
    pub(crate) fn http(&self) -> Option<HttpLocation<'_>> {
        match self {
            Self::Url { url, headers, public } => Some(HttpLocation { url, headers, provider: None, public: *public }),
            Self::Authenticated { url, provider } => Some(HttpLocation { url, headers: &[], provider: Some(provider.as_ref()), public: None }),
            Self::File(_) => None,
        }
    }
}

impl std::fmt::Debug for Location {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Url { url, .. } => f.debug_struct("Url").field("url", &super::net::shown(url)).finish_non_exhaustive(),
            Self::Authenticated { url, .. } => f.debug_struct("Authenticated").field("url", &super::net::shown(url)).finish_non_exhaustive(),
        }
    }
}
