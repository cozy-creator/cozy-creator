use std::sync::Arc;

use base64::{engine::general_purpose::STANDARD, Engine};

use crate::failure::{Failure, Result};
use crate::fetch::{self, Client as Transport, SourcePolicy};
use crate::format::ObjectRef;

use super::provider::from_native;
use super::{Config, TokenProvider};

/// The distribution protocol: objects, and a model's commits by resolution. Authentication
/// stays with TokenProvider.
#[derive(Clone)]
pub struct Endpoint {
    pub(super) inner: Arc<fetch::Endpoint>,
    pub(super) transport: Transport,
}

impl Endpoint {
    /// An endpoint at `url` with the environment's config and `token`.
    pub fn new(url: &str, token: Option<Arc<dyn TokenProvider>>) -> Result<Self> {
        let mut config = Config::from_env();
        config.token = token;
        Self::with_config(url, &config)
    }

    /// Config supplies explicit local storage, generic credentials and optional CA.
    pub fn with_config(url: &str, config: &Config) -> Result<Self> {
        Self::with_config_and_store(url, config, None)
    }

    pub(crate) fn with_config_and_store(
        url: &str,
        config: &Config,
        local_store: Option<crate::store::Store>,
    ) -> Result<Self> {
        let local;
        let is_local = url == "local";
        let url = if is_local {
            if config.cache_dir.as_os_str().is_empty() {
                return crate::failure::fail(
                    crate::failure::Kind::Invalid,
                    "a local endpoint needs cache_dir or TENSORFS_HOME/HOME",
                );
            }
            local = std::path::absolute(&config.cache_dir)
                .map_err(|e| super::io_failure("local endpoint", e))?;
            local.to_str().ok_or_else(|| Failure {
                kind: crate::failure::Kind::Invalid,
                detail: "local endpoint path is not UTF-8".into(),
            })?
        } else {
            url
        };
        let policy = SourcePolicy {
            any_host: true,
            max_redirects: 5,
            ..SourcePolicy::default()
        };
        let transport = match config.ca_der.as_deref() {
            Some(der) => Transport::with_roots(
                policy,
                format!(
                    "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
                    STANDARD.encode(der)
                )
                .as_bytes(),
            )
            .map_err(from_native)?,
            None => Transport::new(policy),
        };
        let token = config.token.clone().map(|provider| {
            Arc::new(super::provider::NativeProvider(provider)) as Arc<dyn fetch::TokenProvider>
        });
        let mut inner = fetch::Endpoint::new(&transport, url, token).map_err(from_native)?;
        if is_local {
            if let Some(store) = local_store {
                inner = inner.with_store(store);
            }
        }
        Ok(Self { inner: Arc::new(inner), transport })
    }

    /// A small object read whole and verified, never cached: a commit's tree or its header.
    pub async fn document(&self, object: &ObjectRef) -> Result<Vec<u8>> {
        self.inner.document(object).await.map_err(from_native)
    }

    /// The commit to record for `tree`, which this endpoint holds, as another model's: one whose header says no path of the computer
    /// that wrote it ([`fetch::Endpoint::without_paths`]).
    pub async fn without_paths(&self, tree: &ObjectRef) -> Result<ObjectRef> {
        self.inner.without_paths(tree).await.map_err(from_native)
    }

    /// The commit of `model_id` at `release` (none: the newest) in `lane` (none: what `hardware`
    /// runs best), without opening it or filling a cache.
    pub async fn resolve(&self, model_id: &str, release: Option<&str>, lane: Option<&str>, hardware: &fetch::Hardware) -> Result<fetch::Resolved> {
        self.inner.resolve(model_id, release, lane, hardware).await.map_err(from_native)
    }

    #[doc(hidden)]
    pub fn inner_arc(&self) -> Arc<fetch::Endpoint> {
        Arc::clone(&self.inner)
    }
}
