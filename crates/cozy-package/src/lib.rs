//! The deterministic compiler from an author's `cozy.toml`, `cozy.lock`, optional `module.wasm` and
//! kernel bundles to a canonical `cozy.package/1` `manifest.json`, with full static validation
//! (`validate_static`, `needs`, `estimate`, and `labels[].when`). A package's own code uses `cozy-sdk`.

pub mod author;
