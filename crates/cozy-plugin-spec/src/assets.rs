//! Static package data asset convention (`assets/*.txt`, `assets/*.json`) for model crates
//! (`cr-439` / `cr-426`). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use serde::de::DeserializeOwned;
use thiserror::Error;

pub const MEDIA_TYPE_TEXT: &str = "text/plain; charset=utf-8";
pub const MEDIA_TYPE_JSON: &str = "application/json";

/// Typed error produced when looking up or parsing a static package asset.
#[derive(Debug, Error)]
pub enum AssetError {
    #[error("package asset `{path}` not found")]
    NotFound { path: String },
    #[error("failed to parse JSON package asset `{path}`: {source}")]
    InvalidJson {
        path: String,
        #[source]
        source: serde_json::Error,
    },
}

/// One static UTF-8 data asset shipped with a model package (`include_str!("../assets/...")`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AssetEntry {
    pub path: &'static str,
    pub media_type: &'static str,
    pub content: &'static str,
}

impl AssetEntry {
    pub const fn text(path: &'static str, content: &'static str) -> Self {
        Self {
            path,
            media_type: MEDIA_TYPE_TEXT,
            content,
        }
    }
    pub const fn json(path: &'static str, content: &'static str) -> Self {
        Self {
            path,
            media_type: MEDIA_TYPE_JSON,
            content,
        }
    }
    pub fn parse_json<T: DeserializeOwned>(&self) -> Result<T, AssetError> {
        let map = |source| AssetError::InvalidJson {
            path: self.path.into(),
            source,
        };
        serde_json::from_str(self.content).map_err(map)
    }
}

/// Zero-allocation compile-time bundle of static package assets (`assets/*.txt`, `assets/*.json`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackageAssetBundle {
    pub entries: &'static [AssetEntry],
}

impl PackageAssetBundle {
    pub const EMPTY: Self = Self { entries: &[] };
    pub const fn new(entries: &'static [AssetEntry]) -> Self {
        Self { entries }
    }
    pub fn get(&self, name: &str) -> Option<&'static AssetEntry> {
        let s = |p: &'static str| p.strip_prefix("assets/").unwrap_or(p);
        let t = name.strip_prefix("assets/").unwrap_or(name);
        self.entries
            .iter()
            .find(|e| e.path == name)
            .or_else(|| self.entries.iter().find(|e| s(e.path) == t))
    }
    pub fn text_asset(&self, name: &str) -> Result<&'static str, AssetError> {
        self.get(name)
            .map(|e| e.content)
            .ok_or_else(|| AssetError::NotFound { path: name.into() })
    }
    pub fn json_asset<T: DeserializeOwned>(&self, name: &str) -> Result<T, AssetError> {
        let entry = self
            .get(name)
            .ok_or_else(|| AssetError::NotFound { path: name.into() })?;
        entry.parse_json()
    }
}

pub fn text_asset(bundle: &PackageAssetBundle, name: &str) -> Result<&'static str, AssetError> {
    bundle.text_asset(name)
}

pub fn json_asset<T: DeserializeOwned>(
    bundle: &PackageAssetBundle,
    name: &str,
) -> Result<T, AssetError> {
    bundle.json_asset(name)
}
