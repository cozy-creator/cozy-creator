//! Host weight bytes shared between worker processes (`strassen::shared_weights`).

#![forbid(unsafe_code)]

use std::fmt;
use std::sync::Arc;

use crate::{Error, Result};

/// Read-only zero-copy view over a cross-process shared host weight slab (`tfs-316`, `var-047`).
pub struct SharedHostWeightMapping {
    slab_id: String, digest: String, offset: usize, len: usize, cuda_registered: bool,
    backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
}
impl SharedHostWeightMapping {
    pub fn new(slab_id: impl Into<String>, digest: impl Into<String>, backing: Arc<dyn AsRef<[u8]> + Send + Sync>, cuda_registered: bool) -> Self {
        let len = (*backing).as_ref().len();
        Self { slab_id: slab_id.into(), digest: digest.into(), offset: 0, len, cuda_registered, backing }
    }
    pub fn slice(&self, offset: usize, len: usize) -> Result<Self> {
        let end = offset.checked_add(len).ok_or_else(|| Error::Weights("shared weight slice overflow".into()))?;
        if end > self.len { return Err(Error::Weights(format!("shared weight slice {offset}..{end} exceeds {}", self.len))); }
        Ok(Self { slab_id: self.slab_id.clone(), digest: self.digest.clone(), offset: self.offset + offset, len, cuda_registered: self.cuda_registered, backing: Arc::clone(&self.backing) })
    }
    #[inline] pub fn as_slice(&self) -> &[u8] { &(*self.backing).as_ref()[self.offset..self.offset + self.len] }
    #[inline] pub fn len(&self) -> usize { self.len }
    #[inline] pub fn is_empty(&self) -> bool { self.len == 0 }
    #[inline] pub fn slab_id(&self) -> &str { &self.slab_id }
    #[inline] pub fn digest(&self) -> &str { &self.digest }
    #[inline] pub fn is_cuda_registered(&self) -> bool { self.cuda_registered }
    #[inline] pub fn backing_addr(&self) -> usize { self.as_slice().as_ptr() as usize }
}
impl AsRef<[u8]> for SharedHostWeightMapping { #[inline] fn as_ref(&self) -> &[u8] { self.as_slice() } }
impl fmt::Debug for SharedHostWeightMapping {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedHostWeightMapping").field("slab_id", &self.slab_id).field("len", &self.len).field("cuda_registered", &self.cuda_registered).finish()
    }
}
pub trait SharedWeightProvider: Send + Sync {
    fn resolve_shared_weight(&self, key: &str) -> Option<Arc<SharedHostWeightMapping>>;
}
