//! RAII [`ScopedArtifact`] handle with automatic best-effort early release on `Drop`.
//!
//! ## Host-Owned Lifecycle Invariant (`cr-405` / Codex #28)
//! [`ScopedArtifact`] RAII drop is an **early-release optimization** that frees remote worker
//! leases or Component Model handles immediately when an intermediate artifact leaves scope
//! (including on `?` early returns and panic unwinds). The host (Engine / Calcifer) always owns
//! final cleanup on process crashes, cancellations, timeouts, and Wasm traps.

use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::future::Future;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::pin::Pin;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use serde::{Serialize, Serializer};

use crate::error::CozyError;
use crate::types::ArtifactRef;

/// Native backend hooks used by [`ScopedArtifact`] for byte reads and best-effort early release.
#[cfg(not(target_arch = "wasm32"))]
pub trait ArtifactBackend: Send + Sync {
    /// Best-effort early release invoked from [`ScopedArtifact::drop`]. Must never panic.
    fn release_best_effort(&self, artifact: &ArtifactRef);

    /// Read raw artifact bytes from Calcifer / Engine.
    fn read_bytes<'a>(
        &'a self,
        artifact: &'a ArtifactRef,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, CozyError>> + Send + 'a>>;
}

/// Owned RAII handle to a Cozy artifact.
///
/// Dropping a [`ScopedArtifact`] releases its lease early unless [`ScopedArtifact::persist`],
/// [`ScopedArtifact::into_persisted`], [`ScopedArtifact::take_handle`], or `ctx.emit_output(...)`
/// was called first.
pub struct ScopedArtifact {
    info: Option<ArtifactRef>,
    persisted: bool,
    #[cfg(not(target_arch = "wasm32"))]
    backend: Option<Arc<dyn ArtifactBackend>>,
    #[cfg(target_arch = "wasm32")]
    wasm_handle: Option<crate::wasm::WasmArtifact>,
}

impl fmt::Debug for ScopedArtifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScopedArtifact")
            .field("id", &self.id())
            .field("media_type", &self.media_type())
            .field("persisted", &self.persisted)
            .finish()
    }
}

impl fmt::Display for ScopedArtifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

impl Serialize for ScopedArtifact {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.to_wire())
    }
}

impl ScopedArtifact {
    /// Construct a native [`ScopedArtifact`] backed by `backend`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_native(info: ArtifactRef, backend: Option<Arc<dyn ArtifactBackend>>) -> Self {
        Self {
            info: Some(info),
            persisted: false,
            backend,
        }
    }

    /// Construct a `wasm32` [`ScopedArtifact`] wrapping a WIT `resource artifact` handle.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn new_wasm(handle: crate::wasm::WasmArtifact) -> Self {
        let info = ArtifactRef::new(handle.id(), Some(handle.media_type()));
        Self {
            info: Some(info),
            persisted: false,
            wasm_handle: Some(handle),
        }
    }

    /// Canonical artifact identifier (`artifact:sha256:...`, `run:...`, `attempt:...`).
    pub fn id(&self) -> &str {
        self.info.as_ref().map_or("", |i| i.id.as_str())
    }

    /// IANA media type (e.g. `"image/png"`), or `"application/octet-stream"` when unspecified.
    pub fn media_type(&self) -> &str {
        self.info
            .as_ref()
            .and_then(|i| i.media_type.as_deref())
            .filter(|s| !s.is_empty())
            .unwrap_or("application/octet-stream")
    }

    /// Wire reference string accepted by downstream Cozy tool calls.
    pub fn to_wire(&self) -> &str {
        self.id()
    }

    /// Clone the underlying metadata [`ArtifactRef`] without transferring ownership.
    pub fn artifact_ref(&self) -> ArtifactRef {
        self.info.clone().unwrap_or_default()
    }

    /// Whether this artifact has been marked persistent / emitted so `Drop` will not release it.
    pub fn is_persisted(&self) -> bool {
        self.persisted
    }

    /// Mark this artifact as persisted so [`Drop`] will NOT release its remote lease early.
    pub fn persist(&mut self) -> &Self {
        self.persisted = true;
        self
    }

    /// Consume this [`ScopedArtifact`] without releasing its lease, returning its detached [`ArtifactRef`].
    pub fn into_persisted(mut self) -> ArtifactRef {
        self.persisted = true;
        self.info.take().unwrap_or_default()
    }

    /// Detach and return the underlying [`ArtifactRef`] without triggering early release on `Drop`.
    pub fn take_handle(mut self) -> Option<ArtifactRef> {
        self.persisted = true;
        self.info.take()
    }

    /// Borrow the underlying WIT resource handle on `wasm32` for `emit-output`.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn wasm_handle(&self) -> Option<&crate::wasm::WasmArtifact> {
        self.wasm_handle.as_ref()
    }

    /// Read raw artifact bytes from the host / Calcifer.
    pub async fn read_bytes(&self) -> Result<Vec<u8>, CozyError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let info = self.info.as_ref().ok_or_else(|| {
                CozyError::validation("artifact_taken", "artifact handle has already been taken")
            })?;
            let backend = self.backend.as_ref().ok_or_else(|| {
                CozyError::validation(
                    "client_detached",
                    "ScopedArtifact is not attached to a Cozy backend",
                )
            })?;
            backend.read_bytes(info).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            let handle = self.wasm_handle.as_ref().ok_or_else(|| {
                CozyError::validation("artifact_taken", "artifact handle has already been taken")
            })?;
            handle.read_bytes()
        }
    }

    /// Download raw artifact bytes and write them to `dest` on native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_to(&self, dest: impl AsRef<Path>) -> Result<usize, CozyError> {
        let bytes = self.read_bytes().await?;
        let dest = dest.as_ref();
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| CozyError::Io(format!("create_dir_all {}: {e}", parent.display())))?;
        }
        tokio::fs::write(dest, &bytes)
            .await
            .map_err(|e| CozyError::Io(format!("write {}: {e}", dest.display())))?;
        Ok(bytes.len())
    }
}

impl Drop for ScopedArtifact {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if !self.persisted
                && let (Some(info), Some(backend)) = (self.info.take(), self.backend.take())
            {
                backend.release_best_effort(&info);
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            // Dropping `self.wasm_handle` invokes the Component Model `resource artifact`
            // destructor on the host (`HostArtifact::drop` -> `on_artifact_dropped`), which
            // releases un-emitted leases immediately while preserving emitted outputs.
            let _ = self.wasm_handle.take();
        }
    }
}
