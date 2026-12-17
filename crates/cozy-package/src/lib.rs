//! Cozy `.wasm` Package Guest SDK & `cozy.toml` Author Compiler (`cozy.package/1`, `xs-247`).
//!
//! - [`guest`]: Guest-side traits, RAII media handles, and `describe()` builders targeting the
//!   versioned WIT host world `cozy:package/host@0.1.0` and `cozy:media/ops@0.1.0`.
//! - [`author`] (`feature = "author"`): Host-side deterministic compiler from author-written
//!   `cozy.toml` + `cozy.lock` + optional `module.wasm` / kernel bundles into canonical
//!   `cozy.package/1` `manifest.json` with full static validation (`validate_static`, `needs`,
//!   `estimate`, and `labels[].when`).

pub mod guest;

#[cfg(feature = "author")]
pub mod author;

pub use guest::{
    AudioHandle, AudioInfo, Describe, FieldBuilder, FunctionBuilder, Host, ImageHandle, ImageInfo,
    MediaOps, PackageDescriptor, WIT_HOST_WORLD, WIT_MEDIA_OPS,
};
