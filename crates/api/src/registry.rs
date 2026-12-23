//! Engine package registry types (`cr-426`, `GET /v1/packages`) and the single
//! `cozy.describe/1` document parser shared across `api`, `engine`, `cozy-runtime`, and Calcifer.
//!
//! Every built-in package described by `cozy __cozy_runtime --describe` and every installed
//! `.wasm` package shares one uniform [`Entry`] shape carrying its source digest and verified
//! `cozy.package/1` interface (including each registered `#[entrypoint]`'s 16-hex `schema_hash`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{interface::Interface, names::ROOT};

/// Format identifier emitted by `cozy __cozy_runtime --describe`.
pub const DESCRIBE_FORMAT: &str = "cozy.describe/1";

fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

/// Normalize a package identifier (`flux.3-klein`, `_/flux.3-klein`, `_/flux.3-klein@0.1.0`)
/// into canonical lowercase `org/name`.
pub fn normalize_package(raw: &str) -> String {
    let trimmed = raw.trim().split('@').next().unwrap_or_default().trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.is_empty() {
        String::new()
    } else if lower.contains('/') {
        lower
    } else {
        format!("{ROOT}/{lower}")
    }
}

/// Validate and normalize a 64-bit `OperationDescriptor::schema_hash` hex string (16 ASCII hex
/// characters, optional `0x`/`0X` prefix, strictly non-zero).
pub fn normalize_schema_hash(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let lower = hex.to_ascii_lowercase();
    (lower != "0000000000000000").then_some(lower)
}

/// Where an installed package entry in [`Registry`] comes from and the content digest of the
/// executable or module that described it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Source {
    /// Built-in package served by the runtime binary (`cozy __cozy_runtime`), stamped with that
    /// binary's SHA-256 digest (`sha256:<64 hex>`).
    Builtin { digest: String },
    /// Installed `.wasm` package, stamped with its module's SHA-256 digest (`sha256:<64 hex>`).
    Wasm { digest: String },
}

impl Source {
    pub fn is_builtin(&self) -> bool {
        matches!(self, Self::Builtin { .. })
    }

    pub fn is_wasm(&self) -> bool {
        matches!(self, Self::Wasm { .. })
    }

    pub fn digest(&self) -> &str {
        match self {
            Self::Builtin { digest } | Self::Wasm { digest } => digest,
        }
    }
}

/// One package registered in [`Registry`] (`GET /v1/packages`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// Canonical `org/name` package identifier (`_/flux.3-klein`, `acme/my-filter`).
    pub package: String,
    /// Additional accepted package identifiers (`_/flux-3-klein`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// Application entrypoint (`flux_3_klein:app`, `wasm:app`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub application: String,
    /// Monotonic card revision within the declared release.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub revision: u64,
    /// RFC 3339 UTC timestamp when this declaration was last updated.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub updated_at: String,
    /// Source of this package (`builtin` runtime binary digest or `.wasm` module digest).
    pub source: Source,
    /// Verified `cozy.package/1` interface JSON (with 16-hex `schema_hash` on registered ops).
    pub interface: Value,
}

impl Entry {
    /// Declared release version (`interface.release`), or empty if absent.
    pub fn release(&self) -> &str {
        self.interface
            .get("release")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    /// Declared one-line summary (`interface.summary`), or empty if absent.
    pub fn summary(&self) -> &str {
        self.interface
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    /// Declared first-party model family (`interface.family`), when present.
    pub fn family(&self) -> Option<&str> {
        crate::interface::family(&self.interface)
    }

    /// True when this package declares the native LLM family (`family == "llm"`).
    pub fn is_llm(&self) -> bool {
        self.family() == Some("llm")
    }

    /// Parse [`Self::interface`] into a typed [`Interface`].
    pub fn parsed_interface(&self) -> Result<Interface, String> {
        Interface::parse(&self.interface)
    }

    /// Whether `query` matches this entry's canonical package id or any of its aliases.
    pub fn matches_package(&self, query: &str) -> bool {
        let needle = normalize_package(query);
        if needle.is_empty() {
            return false;
        }
        self.package.eq_ignore_ascii_case(&needle)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(&needle))
    }

    /// Look up the verified 16-hex `schema_hash` declared on `entrypoint`, if present.
    pub fn schema_hash(&self, entrypoint: &str) -> Option<&str> {
        let target = entrypoint.trim();
        if target.is_empty() {
            return None;
        }
        for entry in crate::interface::entrypoints(&self.interface) {
            if crate::interface::name(entry) == Some(target)
                && let Some(hash) = entry
                    .get("schema_hash")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            {
                return Some(hash);
            }
        }
        None
    }

    /// Collect all verified `(canonical_package, entrypoint, 16-hex schema_hash)` entries on this
    /// package in declaration order.
    pub fn schema_hashes(&self) -> Vec<(String, String, String)> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for entry in crate::interface::entrypoints(&self.interface) {
            let Some(name) = crate::interface::name(entry) else {
                continue;
            };
            let Some(hash) = entry
                .get("schema_hash")
                .and_then(Value::as_str)
                .and_then(normalize_schema_hash)
            else {
                continue;
            };
            if seen.insert(name.to_owned()) {
                out.push((self.package.clone(), name.to_owned(), hash));
            }
        }
        out
    }
}

/// Snapshot of every package served by an Engine instance (`GET /v1/packages`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default)]
    pub packages: Vec<Entry>,
}

impl Registry {
    /// Construct a registry sorted deterministically by canonical package id.
    pub fn new(mut packages: Vec<Entry>) -> Self {
        packages.sort_by(|a, b| a.package.cmp(&b.package));
        Self { packages }
    }

    /// Parse a `cozy.describe/1` JSON document produced by `cozy __cozy_runtime --describe` into
    /// a deterministically sorted [`Registry`], stamping every entry with
    /// `Source::Builtin { digest: runtime_digest }`.
    ///
    /// Fails loudly on any malformed sibling package, invalid/zero `schema_hash`, duplicate
    /// canonical package id, or cross-package alias collision so callers never observe a silently
    /// partial registry.
    pub fn from_describe(raw: &str, runtime_digest: impl Into<String>) -> Result<Self, String> {
        let digest = runtime_digest.into();
        if digest.trim().is_empty() {
            return Err("runtime digest must not be empty".to_owned());
        }
        let doc: Value = serde_json::from_str(raw.trim())
            .map_err(|e| format!("invalid {DESCRIBE_FORMAT} JSON: {e}"))?;
        let fmt = doc
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if fmt != DESCRIBE_FORMAT {
            return Err(format!(
                "unexpected describe document format {fmt:?} (expected \"{DESCRIBE_FORMAT}\")"
            ));
        }
        let raw_packages = doc
            .get("packages")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{DESCRIBE_FORMAT} document is missing `packages` array"))?;

        let mut entries = Vec::with_capacity(raw_packages.len());
        let mut claimed_names: BTreeMap<String, String> = BTreeMap::new();

        for (idx, pkg) in raw_packages.iter().enumerate() {
            let pkg_obj = pkg.as_object().ok_or_else(|| {
                format!("{DESCRIBE_FORMAT} packages[{idx}] must be a JSON object")
            })?;
            let mut interface = pkg_obj
                .get("interface")
                .filter(|v| v.is_object())
                .cloned()
                .ok_or_else(|| {
                    format!("{DESCRIBE_FORMAT} packages[{idx}] is missing `interface` object")
                })?;

            let raw_pkg_id = interface
                .get("package")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    format!(
                        "{DESCRIBE_FORMAT} packages[{idx}] interface is missing non-empty `package`"
                    )
                })?;
            let package = normalize_package(raw_pkg_id);
            if package.is_empty() {
                return Err(format!(
                    "{DESCRIBE_FORMAT} packages[{idx}] has invalid package id {raw_pkg_id:?}"
                ));
            }
            if let Some(existing) = claimed_names.insert(package.clone(), package.clone()) {
                return Err(format!(
                    "{DESCRIBE_FORMAT} duplicate package id `{package}` (collides with `{existing}`)"
                ));
            }

            let mut aliases = Vec::new();
            let mut local_aliases = BTreeSet::new();
            if let Some(raw_aliases) = pkg_obj.get("aliases") {
                let arr = raw_aliases.as_array().ok_or_else(|| {
                    format!("{DESCRIBE_FORMAT} package `{package}` `aliases` must be an array")
                })?;
                for raw_alias in arr {
                    let alias_str = raw_alias.as_str().ok_or_else(|| {
                        format!(
                            "{DESCRIBE_FORMAT} package `{package}` alias must be a string"
                        )
                    })?;
                    let norm = normalize_package(alias_str);
                    if norm.is_empty() || norm == package || !local_aliases.insert(norm.clone()) {
                        continue;
                    }
                    if let Some(existing) = claimed_names.insert(norm.clone(), package.clone()) {
                        return Err(format!(
                            "{DESCRIBE_FORMAT} package `{package}` alias `{norm}` collides with `{existing}`"
                        ));
                    }
                    aliases.push(norm);
                }
            }

            let application = match pkg_obj.get("application") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.trim().to_owned(),
                Some(_) => {
                    return Err(format!(
                        "{DESCRIBE_FORMAT} package `{package}` `application` must be a string"
                    ));
                }
            };
            let revision = match pkg_obj.get("revision") {
                None | Some(Value::Null) => 0,
                Some(v) => v.as_u64().ok_or_else(|| {
                    format!(
                        "{DESCRIBE_FORMAT} package `{package}` `revision` must be an unsigned integer"
                    )
                })?,
            };
            let updated_at = match pkg_obj.get("updated_at") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.trim().to_owned(),
                Some(_) => {
                    return Err(format!(
                        "{DESCRIBE_FORMAT} package `{package}` `updated_at` must be a string"
                    ));
                }
            };

            validate_and_normalize_interface_hashes(&package, &mut interface)?;

            entries.push(Entry {
                package,
                aliases,
                application,
                revision,
                updated_at,
                source: Source::Builtin {
                    digest: digest.clone(),
                },
                interface,
            });
        }

        Ok(Self::new(entries))
    }

    /// Look up a registered package by canonical id (`_/flux.3-klein`), short name
    /// (`flux.3-klein`), versioned ref (`flux.3-klein@0.1.0`), or alias (`flux-3-klein`).
    pub fn find(&self, query: &str) -> Option<&Entry> {
        let needle = normalize_package(query);
        if needle.is_empty() {
            return None;
        }
        self.packages
            .iter()
            .find(|entry| entry.matches_package(&needle))
    }

    /// Look up a registered package by its `module:attribute` application string
    /// (`flux_3_klein:app`, `h3:app`, `orbit:app`).
    pub fn find_by_application(&self, application: &str) -> Option<&Entry> {
        let trimmed = application.trim();
        if !trimmed.contains(':') {
            return None;
        }
        self.packages
            .iter()
            .find(|entry| entry.application.eq_ignore_ascii_case(trimmed))
    }

    /// Look up the verified 16-hex `schema_hash` for `(package_or_alias, entrypoint)`.
    pub fn schema_hash(&self, package: &str, entrypoint: &str) -> Option<&str> {
        self.find(package)?.schema_hash(entrypoint)
    }

    /// Collect all verified `(canonical_package, entrypoint, 16-hex schema_hash)` entries across
    /// every package in this registry.
    pub fn schema_hashes(&self) -> Vec<(String, String, String)> {
        self.packages
            .iter()
            .flat_map(Entry::schema_hashes)
            .collect()
    }

    /// Collect all verified `(canonical_package, entrypoint) -> 16-hex schema_hash` entries.
    pub fn schema_hash_map(&self) -> BTreeMap<(String, String), String> {
        self.schema_hashes()
            .into_iter()
            .map(|(pkg, ep, hash)| ((pkg, ep), hash))
            .collect()
    }
}

fn validate_and_normalize_interface_hashes(
    package: &str,
    interface: &mut Value,
) -> Result<(), String> {
    for key in ["functions", "entrypoints"] {
        let Some(arr) = interface.get_mut(key).and_then(Value::as_array_mut) else {
            continue;
        };
        for func in arr {
            let Some(obj) = func.as_object_mut() else {
                continue;
            };
            let Some(raw_val) = obj.get("schema_hash") else {
                continue;
            };
            if raw_val.is_null() {
                continue;
            }
            let fn_name = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("<unnamed>");
            let raw_str = raw_val.as_str().ok_or_else(|| {
                format!(
                    "invalid non-string schema_hash for {package}.{fn_name} in {DESCRIBE_FORMAT}"
                )
            })?;
            let normalized = normalize_schema_hash(raw_str).ok_or_else(|| {
                format!(
                    "invalid schema_hash {raw_str:?} for {package}.{fn_name} in {DESCRIBE_FORMAT}"
                )
            })?;
            obj.insert("schema_hash".into(), Value::String(normalized));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn from_describe_parses_sorts_normalizes_and_resolves_aliases() {
        let doc = json!({
            "format": DESCRIBE_FORMAT,
            "packages": [
                {
                    "aliases": ["_/qwen-4"],
                    "application": "qwen4:app",
                    "revision": 2,
                    "updated_at": "2026-12-22T00:00:00Z",
                    "interface": {
                        "format": "cozy.package/1",
                        "package": "_/qwen4",
                        "family": "llm",
                        "release": "0.1.0",
                        "functions": [
                            { "name": "ask", "schema_hash": "0xAABBCCDDEEFF0011" }
                        ]
                    }
                },
                {
                    "aliases": ["_/flux-3-klein", "flux.3-klein"],
                    "application": "flux_3_klein:app",
                    "revision": 3,
                    "updated_at": "2026-12-22T00:00:00Z",
                    "interface": {
                        "format": "cozy.package/1",
                        "package": "_/flux.3-klein",
                        "family": "flux3-klein",
                        "release": "0.2.0",
                        "functions": [
                            { "name": "generate", "schema_hash": "0123456789abcdef" },
                            { "name": "upscale", "schema_hash": "0xFEDCBA9876543210" }
                        ]
                    }
                }
            ]
        })
        .to_string();

        let digest = format!("sha256:{}", "a".repeat(64));
        let reg = Registry::from_describe(&doc, &digest).expect("parse describe");
        let ids: Vec<&str> = reg.packages.iter().map(|e| e.package.as_str()).collect();
        assert_eq!(ids, vec!["_/flux.3-klein", "_/qwen4"]);

        let klein = reg.find("flux-3-klein@0.2.0").expect("alias lookup");
        assert_eq!(klein.package, "_/flux.3-klein");
        assert_eq!(klein.aliases, vec!["_/flux-3-klein"]);
        assert_eq!(klein.source, Source::Builtin { digest: digest.clone() });
        assert_eq!(klein.schema_hash("generate"), Some("0123456789abcdef"));
        assert_eq!(klein.schema_hash("upscale"), Some("fedcba9876543210"));
        assert!(!klein.is_llm());

        let qwen = reg
            .find_by_application("qwen4:app")
            .expect("application lookup");
        assert_eq!(qwen.package, "_/qwen4");
        assert!(qwen.is_llm());
        assert_eq!(reg.schema_hash("qwen-4", "ask"), Some("aabbccddeeff0011"));

        // Byte-stable JSON round-trip.
        let encoded_1 = serde_json::to_string(&reg).unwrap();
        let decoded: Registry = serde_json::from_str(&encoded_1).unwrap();
        assert_eq!(decoded, reg);
        assert_eq!(serde_json::to_string(&decoded).unwrap(), encoded_1);
    }

    #[test]
    fn from_describe_rejects_single_invalid_sibling_and_collisions() {
        let digest = format!("sha256:{}", "b".repeat(64));
        let valid_pkg = json!({
            "application": "birefnet:app",
            "interface": {
                "format": "cozy.package/1",
                "package": "_/birefnet",
                "functions": [{ "name": "remove_background", "schema_hash": "1122334455667788" }]
            }
        });

        let cases = [
            // Wrong format.
            json!({ "format": "cozy.describe/99", "packages": [] }),
            // Missing packages array.
            json!({ "format": DESCRIBE_FORMAT }),
            // Single invalid sibling with zero schema_hash.
            json!({
                "format": DESCRIBE_FORMAT,
                "packages": [
                    valid_pkg,
                    {
                        "interface": {
                            "package": "_/broken",
                            "functions": [{ "name": "run", "schema_hash": "0000000000000000" }]
                        }
                    }
                ]
            }),
            // Single invalid sibling with malformed hex schema_hash.
            json!({
                "format": DESCRIBE_FORMAT,
                "packages": [
                    valid_pkg,
                    {
                        "interface": {
                            "package": "_/broken",
                            "functions": [{ "name": "run", "schema_hash": "not-a-hash" }]
                        }
                    }
                ]
            }),
            // Single invalid sibling with non-string schema_hash.
            json!({
                "format": DESCRIBE_FORMAT,
                "packages": [
                    valid_pkg,
                    {
                        "interface": {
                            "package": "_/broken",
                            "functions": [{ "name": "run", "schema_hash": 12345 }]
                        }
                    }
                ]
            }),
            // Single invalid sibling missing interface.package.
            json!({
                "format": DESCRIBE_FORMAT,
                "packages": [
                    valid_pkg,
                    { "interface": { "functions": [] } }
                ]
            }),
            // Duplicate canonical package id.
            json!({
                "format": DESCRIBE_FORMAT,
                "packages": [valid_pkg, valid_pkg]
            }),
            // Alias colliding with sibling's canonical package id.
            json!({
                "format": DESCRIBE_FORMAT,
                "packages": [
                    valid_pkg,
                    {
                        "aliases": ["birefnet"],
                        "interface": { "package": "_/other", "functions": [] }
                    }
                ]
            }),
        ];

        for (i, bad) in cases.iter().enumerate() {
            assert!(
                Registry::from_describe(&bad.to_string(), &digest).is_err(),
                "case #{i} must fail loudly: {bad}"
            );
        }
        assert!(
            Registry::from_describe(&json!({"format": DESCRIBE_FORMAT, "packages": []}).to_string(), "").is_err(),
            "empty runtime digest must fail loudly"
        );
    }
}
