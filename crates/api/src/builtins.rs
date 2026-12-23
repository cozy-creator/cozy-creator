//! Built-in `cozy.package/1` manifests projected directly from [`cozy_model_catalog::CATALOG`]
//! (`cr-402` S3).
//!
//! Every built-in Strassen and native LLM package declares its typed input/output/slot/prompting
//! contract once in pure Rust inside `crates/cozy-model-catalog`. This module projects those
//! specs directly for `api`, `cli`, `calcifer`, `engine`, `cozy-runtime`, and `cozy-eval` with
//! zero static JSON copies.

use std::collections::BTreeMap;
use std::sync::{OnceLock, RwLock};

use cozy_model_catalog::CATALOG;
use cozy_plugin_spec::{LlmUnavailable, ModelSpec, RuntimeKind};
use serde_json::Value;

use crate::{
    calcifer::{
        node,
        tool::{self, Tool},
    },
    interface::Interface,
    names::{ROOT, shown},
    target::Published,
};

/// Which native runtime executes a built-in package.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinRuntime {
    /// Native Strassen diffusion / video DiT / vision worker (`cozy-runtime`).
    Strassen,
    /// Language / vision-language package (`strassen-llm` / `qwen-lm`).
    Llm,
}

impl BuiltinRuntime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strassen => "strassen",
            Self::Llm => "llm",
        }
    }
}

/// Canonical Strassen package IDs compiled and registered in `cozy-runtime`'s
/// `PluginRegistry::default_builtin()`.
///
/// Unmigrated Strassen models removed from the workspace build during `#5423` (`cr-446`) are
/// omitted so Calcifer and Engine refuse them upfront before renting a GPU or downloading weights.
/// Re-add each model here as its `#[entrypoint]` port lands.
pub const SERVABLE_STRASSEN_PACKAGES: &[&str] = &[
    "_/birefnet",
    "_/flux.3-klein",
    "_/qwen-image-2",
    "_/minimax-h3",
    "_/orbit",
    "_/minimax-h3-image",
    "_/p-h3-image",
];

/// Canonical native LLM package IDs served by `strassen-llm` / `qwen-lm`.
pub const SERVABLE_LLM_PACKAGES: &[&str] = &[
    "_/qwen3.5",
    "_/qwen3",
    "_/qwen4",
];

/// Why a built-in package in [`BUILTINS`] cannot run in this build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinUnavailable {
    /// Native LLM/VLM package without a runtime implementation yet (e.g. `_/qwen3.6`).
    Llm(LlmUnavailable),
    /// Built-in Strassen model not yet migrated onto the `#[entrypoint]` runtime (`cr-446` / `#5423`).
    Unmigrated { package: &'static str },
}

impl BuiltinUnavailable {
    /// Stable refusal code on the wire for unmigrated Strassen models.
    pub const UNMIGRATED_CODE: &'static str = "model_unmigrated";

    /// Stable refusal code on the wire (`llm_unavailable` or `model_unmigrated`).
    pub const fn code(self) -> &'static str {
        match self {
            Self::Llm(_) => LlmUnavailable::CODE,
            Self::Unmigrated { .. } => Self::UNMIGRATED_CODE,
        }
    }
}

impl std::fmt::Display for BuiltinUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Llm(err) => err.fmt(f),
            Self::Unmigrated { package } => write!(
                f,
                "built-in package `{package}` is not yet enabled in this build (pending migration to the native #[entrypoint] runtime)"
            ),
        }
    }
}

impl std::error::Error for BuiltinUnavailable {}

/// One built-in package shipped natively with Cozy, projected from a [`ModelSpec`].
#[derive(Clone, Copy, Debug)]
pub struct BuiltinPackage {
    /// Canonical Hub package name (`_/flux-2`).
    pub package: &'static str,
    /// Additional accepted package names / legacy spellings (`_/flux-3-klein`, `_/upscale-dat2`).
    pub aliases: &'static [&'static str],
    /// Canonical release version of the `cozy.package/1` manifest.
    pub release: &'static str,
    /// Monotonic card revision within `release` used to break ties against equal-version Hub cards.
    pub revision: u64,
    /// RFC 3339 UTC timestamp when this manifest was last updated (tie-breaker after `revision`).
    pub updated_at: &'static str,
    /// Application entrypoint (`module:app`) passed in `executor_api::Start.application`.
    pub application: &'static str,
    /// Human-readable one-line summary (also drives `tool::title`).
    pub summary: &'static str,
    /// Native runtime that executes this package.
    pub runtime: BuiltinRuntime,
    /// Canonical Strassen model family slug (`ModelSpec::family`), when backed by a Strassen plugin.
    pub model_family: Option<&'static str>,
    /// Single-source-of-truth [`ModelSpec`] from [`cozy_model_catalog::CATALOG`].
    pub spec: &'static ModelSpec,
}

const fn eq_str_const(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn contains_str_const(list: &[&str], needle: &str) -> bool {
    let mut i = 0;
    while i < list.len() {
        if eq_str_const(list[i], needle) {
            return true;
        }
        i += 1;
    }
    false
}

const fn project_spec(spec: &'static ModelSpec) -> BuiltinPackage {
    let runtime = match spec.runtime {
        RuntimeKind::Strassen => BuiltinRuntime::Strassen,
        RuntimeKind::NativeLlm => BuiltinRuntime::Llm,
    };
    let model_family = match spec.runtime {
        RuntimeKind::Strassen => Some(spec.family),
        RuntimeKind::NativeLlm => None,
    };
    BuiltinPackage {
        package: spec.id,
        aliases: spec.aliases,
        release: spec.release,
        revision: spec.revision,
        updated_at: spec.updated_at,
        application: spec.application,
        summary: spec.summary,
        runtime,
        model_family,
        spec,
    }
}

impl BuiltinPackage {
    /// Whether this build can run this specific built-in package natively.
    ///
    /// Matches the exact packages compiled and registered in `cozy-runtime`'s
    /// `PluginRegistry::default_builtin()`: migrated `#[entrypoint]` Strassen models in
    /// [`SERVABLE_STRASSEN_PACKAGES`] and native LLMs in [`SERVABLE_LLM_PACKAGES`]. Unmigrated
    /// Strassen models refuse early with `model_unmigrated` and unimplemented LLM families
    /// (`_/qwen3.6`) refuse early with `llm_unavailable` before any download or GPU
    /// rental.
    pub const fn servable(&self) -> Result<(), BuiltinUnavailable> {
        match self.runtime {
            BuiltinRuntime::Strassen => {
                if contains_str_const(SERVABLE_STRASSEN_PACKAGES, self.package) {
                    Ok(())
                } else {
                    Err(BuiltinUnavailable::Unmigrated {
                        package: self.package,
                    })
                }
            }
            BuiltinRuntime::Llm => {
                if contains_str_const(SERVABLE_LLM_PACKAGES, self.package) {
                    Ok(())
                } else {
                    Err(BuiltinUnavailable::Llm(LlmUnavailable))
                }
            }
        }
    }

    /// Display name without the official `_/` prefix (`flux-2`).
    pub fn shown(&self) -> String {
        shown(self.package)
    }

    /// Human-readable package title (`FLUX.2 Klein`, `MiniMax H3`, `Qwen Image 2.1`).
    pub fn title(&self) -> String {
        if self.package == "_/flux-2" {
            return "FLUX.2 Klein".to_owned();
        }
        tool::title(&self.shown(), self.summary)
    }

    /// Project the canonical `cozy.package/1` manifest JSON directly from [`Self::spec`],
    /// stamping any verified runtime `OperationDescriptor::schema_hash` registered for this
    /// built-in package's entrypoints (`GEMINI-NEXT-11` §4 #6).
    pub fn interface_value(&self) -> Value {
        let mut doc = self.spec.to_package_manifest_json();
        stamp_interface_schema_hashes(&mut doc);
        doc
    }

    /// Look up the verified runtime `OperationDescriptor::schema_hash` (16 lowercase hex chars)
    /// published for `entrypoint` on this built-in package, if registered.
    pub fn schema_hash(&self, entrypoint: &str) -> Option<String> {
        schema_hash(self.package, entrypoint)
    }

    /// Parse the projected `cozy.package/1` JSON into a typed [`Interface`].
    pub fn interface(&self) -> Interface {
        let value = self.interface_value();
        Interface::parse(&value)
            .expect("projected built-in package manifest parses cleanly")
    }

    /// All canvas tools (`@app.tool` entrypoints producing media or text) declared by this package.
    pub fn tools(&self) -> Vec<Tool> {
        let interface = self.interface();
        let mut tools = tool::tools_of(self.package, self.release, &interface, self.summary);
        let title = self.title();
        for t in &mut tools {
            t.package_title = title.clone();
        }
        tools
    }
}

const BUILTINS_LEN: usize = CATALOG.len();
const BUILTINS_ARRAY: [BuiltinPackage; BUILTINS_LEN] = {
    let mut out = [project_spec(CATALOG[0]); BUILTINS_LEN];
    let mut i = 1;
    while i < BUILTINS_LEN {
        out[i] = project_spec(CATALOG[i]);
        i += 1;
    }
    out
};

/// All built-in Strassen and native LLM packages bundled with Cozy.
pub const BUILTINS: &[BuiltinPackage] = &BUILTINS_ARRAY;

/// Every built-in Strassen and LLM package shipped with Cozy.
pub fn all() -> &'static [BuiltinPackage] {
    BUILTINS
}

/// Normalize a package identifier (`flux-2`, `_/flux-2`, `_/flux-2@0.13.2`) into canonical lowercase `org/name`.
fn normalize_package(raw: &str) -> String {
    let trimmed = raw.trim().split('@').next().unwrap_or_default().trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains('/') {
        lower
    } else if lower.is_empty() {
        String::new()
    } else {
        format!("{ROOT}/{lower}")
    }
}

/// Canonical package key resolving built-in aliases (`flux-3-klein` -> `_/flux.3-klein`).
fn canonical_schema_package(raw: &str) -> String {
    find(raw)
        .map(|b| b.package.to_owned())
        .unwrap_or_else(|| normalize_package(raw))
}

fn normalize_schema_hash_hex(raw: &str) -> Option<String> {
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

fn runtime_schema_hashes() -> &'static RwLock<BTreeMap<(String, String), String>> {
    static HASHES: OnceLock<RwLock<BTreeMap<(String, String), String>>> = OnceLock::new();
    HASHES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Register verified runtime `OperationDescriptor::schema_hash` values (`(package, entrypoint,
/// 16-hex hash)`) published by `cozy-runtime` (`OperationRegistration`) or parsed from
/// `cozy __cozy_runtime --describe` (`GEMINI-NEXT-11` §4 #6).
pub fn register_schema_hashes<I>(entries: I) -> usize
where
    I: IntoIterator<Item = (String, String, String)>,
{
    let mut map = runtime_schema_hashes()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let mut inserted = 0usize;
    for (pkg, ep, hash) in entries {
        let canonical = canonical_schema_package(&pkg);
        let ep_trimmed = ep.trim();
        let Some(norm_hash) = normalize_schema_hash_hex(&hash) else {
            continue;
        };
        if canonical.is_empty() || ep_trimmed.is_empty() {
            continue;
        }
        map.insert((canonical, ep_trimmed.to_owned()), norm_hash);
        inserted += 1;
    }
    inserted
}

/// Parse `(canonical_package, entrypoint_name, 16-hex schema_hash)` entries from a
/// `cozy.describe/1` JSON document produced by `cozy __cozy_runtime --describe`.
pub fn parse_describe_schema_hashes(raw: &str) -> Result<Vec<(String, String, String)>, String> {
    let doc: Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("invalid cozy.describe/1 JSON: {e}"))?;
    let fmt = doc
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if fmt != "cozy.describe/1" {
        return Err(format!(
            "unexpected describe document format {fmt:?} (expected \"cozy.describe/1\")"
        ));
    }
    let packages = doc
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| "cozy.describe/1 document is missing `packages` array".to_owned())?;
    let mut out = Vec::new();
    for pkg in packages {
        let Some(iface) = pkg.get("interface") else {
            continue;
        };
        let Some(pkg_id) = iface
            .get("package")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            continue;
        };
        let canonical = canonical_schema_package(pkg_id);
        let funcs = iface
            .get("functions")
            .and_then(Value::as_array)
            .or_else(|| iface.get("entrypoints").and_then(Value::as_array));
        let Some(funcs) = funcs else {
            continue;
        };
        for func in funcs {
            let Some(name) = func
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                continue;
            };
            let Some(raw_hash) = func.get("schema_hash").and_then(Value::as_str) else {
                continue;
            };
            let Some(norm_hash) = normalize_schema_hash_hex(raw_hash) else {
                return Err(format!(
                    "invalid schema_hash {raw_hash:?} for {canonical}.{name} in cozy.describe/1"
                ));
            };
            out.push((canonical.clone(), name.to_owned(), norm_hash));
        }
    }
    Ok(out)
}

/// Parse and register built-in entrypoint `schema_hash` values from a `cozy.describe/1` document.
pub fn register_schema_hashes_from_describe_json(raw: &str) -> Result<usize, String> {
    let entries = parse_describe_schema_hashes(raw)?;
    Ok(register_schema_hashes(entries))
}

/// Number of built-in `(package, entrypoint)` schema hashes currently published in-process.
pub fn registered_schema_hash_count() -> usize {
    runtime_schema_hashes()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .len()
}

/// Look up the verified runtime `OperationDescriptor::schema_hash` for `(package, entrypoint)`.
pub fn schema_hash(package: &str, entrypoint: &str) -> Option<String> {
    let canonical = canonical_schema_package(package);
    let ep = entrypoint.trim();
    if canonical.is_empty() || ep.is_empty() {
        return None;
    }
    runtime_schema_hashes()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(canonical, ep.to_owned()))
        .cloned()
}

/// Look up the verified runtime `OperationDescriptor::schema_hash` by application string
/// (`flux_3_klein:app`, `qwen_image_2:app`, etc.) and entrypoint name.
pub fn schema_hash_for_application(application: &str, entrypoint: &str) -> Option<String> {
    let builtin = find_by_application(application)?;
    schema_hash(builtin.package, entrypoint)
}

/// Stamp `schema_hash` onto functions in a `cozy.package/1` (or normalized) interface document
/// using `lookup(canonical_package, entrypoint_name)` whenever a function omits `schema_hash`.
pub fn stamp_interface_schema_hashes_with(
    interface: &mut Value,
    mut lookup: impl FnMut(&str, &str) -> Option<String>,
) {
    let canonical = interface
        .get("package")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(canonical_schema_package)
        .or_else(|| {
            interface
                .get("application")
                .and_then(Value::as_str)
                .and_then(find_by_application)
                .map(|b| b.package.to_owned())
        });
    let Some(pkg) = canonical.filter(|s| !s.is_empty()) else {
        return;
    };
    for key in ["functions", "entrypoints"] {
        if let Some(arr) = interface.get_mut(key).and_then(Value::as_array_mut) {
            for func in arr {
                let Some(obj) = func.as_object_mut() else {
                    continue;
                };
                if obj
                    .get("schema_hash")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
                {
                    continue;
                }
                let Some(name) = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                else {
                    continue;
                };
                if let Some(hash) = lookup(&pkg, &name) {
                    obj.insert("schema_hash".into(), Value::String(hash));
                }
            }
        }
    }
}

/// Stamp registered runtime `schema_hash` values onto a built-in package interface JSON document.
pub fn stamp_interface_schema_hashes(interface: &mut Value) {
    if registered_schema_hash_count() == 0 {
        return;
    }
    stamp_interface_schema_hashes_with(interface, schema_hash);
}

/// Look up a built-in package by canonical name (`_/flux-2`), short name (`flux-2`), or alias (`flux-3-klein`).
pub fn find(package: &str) -> Option<&'static BuiltinPackage> {
    let needle = normalize_package(package);
    if needle.is_empty() {
        return None;
    }
    BUILTINS.iter().find(|builtin| {
        builtin.package.eq_ignore_ascii_case(&needle)
            || builtin
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(&needle))
    })
}

/// Look up a built-in package by its `executor_api::Start.application` entrypoint (`flux_2:app`,
/// `h3:app`, `orbit:app`). Only matches `module:attribute` strings so synthetic test labels do not
/// accidentally override explicit schema defaults.
pub fn find_by_application(application: &str) -> Option<&'static BuiltinPackage> {
    let trimmed = application.trim();
    if !trimmed.contains(':') {
        return None;
    }
    BUILTINS
        .iter()
        .find(|builtin| builtin.application.eq_ignore_ascii_case(trimmed))
}

/// Whether `package` names one of Cozy's built-in Strassen/LLM packages.
pub fn is_builtin(package: &str) -> bool {
    find(package).is_some()
}

/// All canvas tools across every built-in Strassen and LLM package.
pub fn tools() -> Vec<Tool> {
    BUILTINS.iter().flat_map(BuiltinPackage::tools).collect()
}

/// Look up a single built-in tool by its tool id (`flux-2/image`, `_/flux-2/image`, `orbit/orbit`,
/// or a single-function package name like `orbit`).
pub fn tool_of(tool_id: &str) -> Option<Tool> {
    let plain = node::plain(tool_id.trim());
    let parsed = Published::parse(plain).ok()?;
    let builtin = find(&parsed.package)?;
    let tools = builtin.tools();
    match parsed.function.as_deref() {
        Some(function) => tools.into_iter().find(|tool| tool.function == function),
        None if tools.len() == 1 => tools.into_iter().next(),
        None => None,
    }
}

/// Whether this build can run the built-in callable `tool_id` (`flux.3-klein/image`,
/// `qwen3.5/ask`, `birefnet/remove_background`, `qwen4/ask`); a package that isn't built in is
/// Engine's to judge.
pub fn servable(tool_id: &str) -> Result<(), BuiltinUnavailable> {
    let plain = node::plain(tool_id.trim());
    let package = Published::parse(plain).map_or_else(|_| plain.to_owned(), |parsed| parsed.package);
    find(&package).map_or(Ok(()), BuiltinPackage::servable)
}

/// Look up a retired-field refusal reason declared by a built-in [`ModelSpec`] for `tool_or_pkg`
/// (`flux-2/image`, `_/minimax-h3/generate@0.29.0`, `minimax-h3`, etc.).
pub fn retired_field_reason(tool_or_pkg: &str, field: &str) -> Option<String> {
    let plain = node::plain(tool_or_pkg.trim());
    let (pkg, ep) = match Published::parse(plain) {
        Ok(parsed) => (parsed.package, parsed.function),
        Err(_) => (plain.to_owned(), None),
    };
    let builtin = find(&pkg)?;
    match builtin.spec.check_retired_field(ep.as_deref(), field) {
        Ok(()) => None,
        Err(cozy_plugin_spec::SchemaError::RetiredField { reason, .. }) => Some(reason),
        Err(_) => None,
    }
}

/// Fills what `input` leaves out of a Qwen `ask` with plain settings (cr-445). Unset, they mean the model's own published sampling, which
/// suits a chat; a judge, a router or an enhancer needs the same answer to the same question, and its seed so that answer is reused.
pub fn plain_sampling(target: &str, input: &mut serde_json::Map<String, Value>) {
    let name = target.split('@').next().unwrap_or(target);
    let has_top_k = match name.strip_prefix("_/").unwrap_or(name) {
        "qwen3/ask" | "qwen3.5/ask" | "qwen4/ask" => true,
        "qwen3.6/ask" => false,
        _ => return,
    };
    let mut plain = |field: &str, value: Value| {
        input.entry(field).or_insert(value);
    };
    plain("max_tokens", 1024.into());
    plain("temperature", 0.0.into());
    plain("top_p", 1.0.into());
    plain("presence_penalty", 0.0.into());
    plain("seed", 0.into());
    if has_top_k {
        plain("top_k", 0.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn all_builtin_manifests_parse_and_produce_tools() {
        assert_eq!(BUILTINS.len(), 27);
        let mut packages = HashSet::new();
        let mut apps = HashSet::new();
        for builtin in BUILTINS {
            assert!(
                packages.insert(builtin.package),
                "duplicate built-in package {}",
                builtin.package
            );
            assert!(
                apps.insert(builtin.application),
                "duplicate built-in application {}",
                builtin.application
            );
            assert!(
                builtin
                    .release
                    .trim_start_matches('v')
                    .parse::<pep440_rs::Version>()
                    .is_ok(),
                "{} must declare a valid release version: {:?}",
                builtin.package,
                builtin.release
            );
            assert!(
                builtin.revision >= 1,
                "{} must declare revision >= 1",
                builtin.package
            );
            assert!(
                builtin.updated_at.parse::<jiff::Timestamp>().is_ok(),
                "{} must declare a valid RFC 3339 updated_at timestamp: {:?}",
                builtin.package,
                builtin.updated_at
            );
            let value = builtin.interface_value();
            assert_eq!(
                crate::interface::format(&value),
                "cozy.package/1",
                "{} must declare cozy.package/1",
                builtin.package
            );
            assert_eq!(
                crate::interface::application(&value),
                Some(builtin.application),
                "{} application mismatch",
                builtin.package
            );
            crate::package_manifest::PackageManifest::validate_for_publish(&value)
                .unwrap_or_else(|errs| {
                    panic!(
                        "{} failed strict cozy.package/1 publish validation: {errs:?}",
                        builtin.package
                    )
                });
            let interface = builtin.interface();
            assert!(
                !interface.callables.is_empty(),
                "{} must expose callables",
                builtin.package
            );
            assert!(
                interface.unavailable.is_empty(),
                "{} has unavailable callables: {:?}",
                builtin.package,
                interface.unavailable
            );
            let tools = builtin.tools();
            assert!(
                !tools.is_empty(),
                "{} must expose at least one canvas tool",
                builtin.package
            );
            for tool in &tools {
                assert!(!tool.id.is_empty());
                assert!(!tool.makes.is_empty());
                assert!(!tool.label.is_empty());
            }
        }
    }

    #[test]
    fn lookup_by_package_alias_and_application() {
        assert_eq!(find("flux-2").map(|b| b.package), Some("_/flux-2"));
        assert_eq!(find("ideogram-4-6").map(|b| b.package), Some("_/ideogram-4-6"));
        assert_eq!(find("ideogram-4.6").map(|b| b.package), Some("_/ideogram-4-6"));
        assert_eq!(find("hy-nomas").map(|b| b.package), Some("_/hy-nomas"));
        assert_eq!(find("hynomas").map(|b| b.package), Some("_/hy-nomas"));
        assert_eq!(
            find_by_application("hy_nomas:app").map(|b| b.package),
            Some("_/hy-nomas")
        );
        assert_eq!(find("_/flux-2@0.13.2").map(|b| b.package), Some("_/flux-2"));
        assert_eq!(
            find("flux-3-klein").map(|b| b.package),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find("upscale-dat2").map(|b| b.package),
            Some("_/upscale-models")
        );
        assert_eq!(
            find_by_application("h3:app").map(|b| b.package),
            Some("_/minimax-h3")
        );
        assert_eq!(
            find_by_application("flux_3_klein:app").map(|b| b.package),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find_by_application("qwen_image_2:app").map(|b| b.package),
            Some("_/qwen-image-2")
        );
        assert_eq!(
            find("hidream-o1").map(|b| b.package),
            Some("_/hidream-o1")
        );
        assert_eq!(
            find_by_application("hidream_o1:app").map(|b| b.package),
            Some("_/hidream-o1")
        );
        assert_eq!(find("qwen4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(find("_/qwen4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(find("qwen-4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(
            find_by_application("qwen4:app").map(|b| b.package),
            Some("_/qwen4")
        );
        assert_eq!(
            find("qwen4").map(|b| b.runtime),
            Some(BuiltinRuntime::Llm)
        );
        assert!(tool_of("flux-2/image").is_some());
        assert!(tool_of("qwen4/write").is_some());
        assert!(tool_of("hidream-o1/generate").is_some());
        assert!(tool_of("_/minimax-h3/generate").is_some());
        assert!(tool_of("orbit").is_some());
    }

    #[test]
    fn builtin_image_models_expose_owner_approved_default_megapixels() {
        let check_default = |pkg: &str, ep_name: &str, expected: serde_json::Value| {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed = builtin.interface_value();
            let ep = parsed["functions"]
                .as_array()
                .expect("functions array")
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
            let field = ep["request"]["fields"]
                .as_array()
                .expect("request fields")
                .iter()
                .find(|f| f["name"] == "megapixels")
                .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing megapixels field"));
            assert_eq!(
                field["default"], expected,
                "{pkg}/{ep_name} field default megapixels mismatch"
            );
        };

        // Owner decision (2026-12-18): Default all image generation/edit models to 4 MP
        // (keeping explicit `megapixels` overrides and dedicated `upscale` defaults at 4 MP / 8 MP).
        check_default("qwen-image-2", "generate", serde_json::json!(4));
        check_default("qwen-image-2", "generate_turbo", serde_json::json!(4));
        check_default("qwen-image-2", "image", serde_json::json!(4));
        check_default("qwen-image-2", "upscale", serde_json::json!(4));

        check_default("flux-2", "image", serde_json::json!(4));
        check_default("flux-2", "upscale", serde_json::json!(4));

        check_default("flux.3-klein", "image", serde_json::json!(4));
        check_default("flux.3-klein", "upscale", serde_json::json!(4));

        check_default("krea-2", "image", serde_json::json!(4));

        check_default("ideogram-4-6", "generate", serde_json::Value::Null);
        check_default("ideogram-4-6", "image", serde_json::json!(4));

        check_default("moss-image", "image", serde_json::json!(4));
        check_default("moss-image", "upscale", serde_json::json!(4));

        check_default("p-h3-image", "generate", serde_json::Value::Null);
        check_default("p-h3-image", "upscale", serde_json::json!(8));

        check_default("minimax-h3-image", "generate", serde_json::Value::Null);
        check_default("hidream-o1", "generate", serde_json::Value::Null);

        check_default("fibo-2", "image", serde_json::json!(4));
        check_default("hunyuan-image-3", "image", serde_json::json!(4));
        check_default("anima", "image", serde_json::json!("4"));
        check_default("sdxl", "image", serde_json::json!(4));
        check_default("sdxl", "upscale", serde_json::json!(8));
    }

    #[test]
    fn flux_2_builtin_declares_on_demand_turbo_lora_slot_gated_on_request_turbo() {
        let builtin = find("flux-2").expect("flux-2 builtin");
        let parsed = builtin.interface_value();
        let entrypoints = parsed["functions"].as_array().expect("functions");
        let image = entrypoints
            .iter()
            .find(|e| e["name"] == "image")
            .expect("flux-2/image");
        let turbo_slot = image["models"]
            .as_array()
            .expect("image.models")
            .iter()
            .find(|m| m["path"] == "image.models.turbo_lora")
            .expect("flux-2/image missing turbo_lora slot");
        assert_eq!(turbo_slot["default"], "fal/flux-2-dev-turbo@0.2.0");
        assert_eq!(turbo_slot["class"], "Flux2TurboLoRA");
        assert_eq!(turbo_slot["on_demand"], true);
        assert_eq!(turbo_slot["needs"], "request.turbo");
        for ep_name in ["generate", "generate_turbo"] {
            let ep = entrypoints
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("flux-2/{ep_name}"));
            let slot = ep["models"]
                .as_array()
                .expect("models")
                .iter()
                .find(|m| m["path"] == format!("{ep_name}.models.turbo_lora"))
                .unwrap_or_else(|| panic!("flux-2/{ep_name} missing turbo_lora slot"));
            assert_eq!(slot["default"], "fal/flux-2-dev-turbo@0.2.0");
            assert_eq!(slot["on_demand"], true);
        }
    }

    #[test]
    fn sdxl_builtin_defaults_image_to_4mp_keeps_upscale_at_8mp_and_exposes_hidiffusion() {
        let builtin = find("sdxl").expect("sdxl builtin");
        let parsed = builtin.interface_value();
        let entrypoints = parsed["functions"].as_array().expect("functions array");

        let generate = entrypoints
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("sdxl/generate entrypoint");
        let hi_field = generate["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "hidiffusion")
            .expect("sdxl/generate missing hidiffusion field");
        assert_eq!(hi_field["default"], serde_json::Value::Null);
        assert_eq!(hi_field["type"], serde_json::json!({ "union": ["bool", "null"] }));
        assert_eq!(hi_field["wire"], "optional");

        // Owner decision (2026-12-18): SDXL image box defaults to 4 MP (upscale stays 8 MP).
        let image = entrypoints
            .iter()
            .find(|e| e["name"] == "image")
            .expect("sdxl/image entrypoint");
        let img_mp = image["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .expect("sdxl/image missing megapixels field");
        assert_eq!(img_mp["default"], 4);
        assert_eq!(img_mp["type"], serde_json::json!({ "literal": [1, 2, 4, 8, 16] }));

        let upscale = entrypoints
            .iter()
            .find(|e| e["name"] == "upscale")
            .expect("sdxl/upscale entrypoint");
        let up_mp = upscale["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .expect("sdxl/upscale missing megapixels field");
        assert_eq!(up_mp["default"], 8);
    }

    #[test]
    fn qwen_image_2_and_ideogram_4_6_builtins_omit_retired_preserve_toggles() {
        // Owner decision (2026-12-13): hard-cut raw `keep_unchanged` (qwen-image-2) and `snapback`
        // (ideogram-4-6) toggles in favor of `<edit:name>` automatic smart pixel preservation.
        // Owner decision (2026-12-23): remove the `transparent` toggle on qwen-image-2 and retire loudly.
        for (pkg, eps, retired_key) in [
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..], "keep_unchanged"),
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..], "transparent"),
            ("ideogram-4-6", &["generate", "image"][..], "snapback"),
        ] {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed = builtin.interface_value();
            assert!(
                parsed["retired_fields"].get(retired_key).is_some(),
                "{pkg} must declare retired_fields.{retired_key}"
            );
            let entrypoints = parsed["functions"].as_array().expect("functions array");
            for ep_name in eps {
                let ep = entrypoints
                    .iter()
                    .find(|e| e["name"] == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
                assert!(
                    !ep["request"]["fields"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|f| f["name"] == retired_key),
                    "{pkg}/{ep_name} must not expose retired field `{retired_key}`"
                );
            }
        }
    }

    #[test]
    fn face_identity_builtin_exposes_refine_faces_and_swap_face_tools() {
        let builtin = find("face-identity").expect("face-identity builtin");
        assert_eq!(builtin.package, "_/face-identity");
        assert_eq!(builtin.application, "face_identity:app");
        assert_eq!(builtin.runtime, BuiltinRuntime::Strassen);
        assert_eq!(builtin.model_family, Some("face-identity"));
        for alias in ["face-detailer", "face-swap", "refine-faces", "swap-face"] {
            assert_eq!(
                find(alias).map(|b| b.package),
                Some("_/face-identity"),
                "alias {alias} must resolve to _/face-identity"
            );
        }
        assert_eq!(
            find_by_application("face_identity:app").map(|b| b.package),
            Some("_/face-identity")
        );

        let extract = tool_of("face-identity/extract_faces").expect("extract_faces tool");
        assert_eq!(extract.id, "face-identity/extract_faces");
        assert_eq!(extract.label, "Extract faces");
        assert!(extract.fields.iter().any(|f| f.field == "references"));

        let refine = tool_of("face-identity/refine_faces").expect("refine_faces tool");
        assert_eq!(refine.id, "face-identity/refine_faces");
        assert_eq!(refine.label, "Refine faces");
        assert!(refine.fields.iter().any(|f| f.field == "image"));
        assert!(refine.fields.iter().any(|f| f.field == "references"));
        assert!(refine.fields.iter().any(|f| f.field == "strength"));

        let swap = tool_of("face-identity/swap_face").expect("swap_face tool");
        assert_eq!(swap.id, "face-identity/swap_face");
        assert_eq!(swap.label, "Swap face");
        assert!(swap.fields.iter().any(|f| f.field == "image"));
        assert!(swap.fields.iter().any(|f| f.field == "references"));
        assert!(swap.fields.iter().any(|f| f.field == "strength"));

        let parsed = builtin.interface_value();
        let entrypoints = parsed["functions"].as_array().expect("functions array");
        assert_eq!(entrypoints.len(), 3);
        let extract_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "extract_faces")
            .expect("extract_faces entrypoint");
        assert_eq!(
            extract_ep["models"].as_array().unwrap().len(),
            1,
            "extract_faces must declare only face_detector"
        );
        let refine_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "refine_faces")
            .expect("refine_faces entrypoint");
        let refine_strength = refine_ep["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "strength")
            .unwrap();
        assert_eq!(refine_strength["default"], 0.45);
        let swap_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "swap_face")
            .expect("swap_face entrypoint");
        let swap_strength = swap_ep["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "strength")
            .unwrap();
        assert_eq!(swap_strength["default"], 1.0);
    }

    #[test]
    fn edit_capable_builtins_declare_edit_frame_and_hunyuan_declares_megapixels() {
        for (pkg, eps) in [
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..]),
            ("ideogram-4-6", &["generate", "image"][..]),
            ("flux-2", &["generate", "generate_turbo", "image"][..]),
            ("flux.3-klein", &["generate", "generate_turbo", "image"][..]),
            ("minimax-h3-image", &["generate"][..]),
            ("p-h3-image", &["generate"][..]),
            ("sdxl", &["generate", "image"][..]),
            ("fibo-2", &["generate", "generate_turbo", "image"][..]),
        ] {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed = builtin.interface_value();
            let entrypoints = parsed["functions"].as_array().expect("functions array");
            for ep_name in eps {
                let ep = entrypoints
                    .iter()
                    .find(|e| e["name"] == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
                let field = ep["request"]["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|f| f["name"] == "edit_frame")
                    .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing edit_frame field"));
                assert_eq!(field["default"], serde_json::Value::Null);
                assert_eq!(field["wire"], "optional");
                assert_eq!(field["extra"]["hidden"], true);
                assert_eq!(field["extra"]["advanced"], true);
            }
            let iface = builtin.interface();
            for ep_name in eps {
                let callable = iface
                    .callables
                    .iter()
                    .find(|c| c.name == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} parsed interface missing {ep_name}"));
                assert!(
                    callable.field("edit_frame").is_some(),
                    "{pkg}/{ep_name} parsed callable missing edit_frame"
                );
            }
        }

        let hunyuan = find("hunyuan-image-3").expect("hunyuan-image-3 builtin");
        assert_eq!(hunyuan.release, "0.13.2");
        let iface = hunyuan.interface();
        for ep_name in ["generate", "generate_turbo", "image"] {
            let callable = iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("hunyuan-image-3 missing {ep_name}"));
            assert!(
                callable.field("megapixels").is_some(),
                "hunyuan-image-3/{ep_name} must declare megapixels"
            );
        }
    }

    #[test]
    fn legacy_python_packages_are_not_builtins() {
        for legacy in [
            "ideogram-4",
            "qwen-image",
            "seedvr2",
            "pan2",
            "minimax-h3-tools",
        ] {
            assert!(
                !is_builtin(legacy),
                "legacy Python package {legacy} must not be a built-in"
            );
        }
    }

    #[test]
    fn recipe_lanes_are_declared_quantize_weights_outputs() {
        for builtin in BUILTINS {
            let doc = builtin.interface_value();
            let recipes = doc["recipes"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default();
            let quantize_ep = doc["functions"]
                .as_array()
                .and_then(|eps| eps.iter().find(|e| e["name"] == "quantize"));
            let weights_outputs: HashSet<&str> = quantize_ep
                .and_then(|ep| ep["weights_outputs"].as_array())
                .into_iter()
                .flatten()
                .filter_map(|w| w["output_id"].as_str())
                .collect();

            for recipe in recipes {
                let rname = recipe["name"].as_str().unwrap_or("<unnamed>");
                let lane = recipe["lane"].as_str().unwrap_or_default();
                assert!(
                    weights_outputs.contains(lane),
                    "{} recipe {rname} lane {lane:?} missing from quantize.weights_outputs ({weights_outputs:?})",
                    builtin.package
                );
            }
        }

        for pkg in ["qwen3", "qwen3.5", "qwen3.6"] {
            let doc = find(pkg).expect("qwen builtin").interface_value();
            let lanes: HashSet<&str> = doc["recipes"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r["lane"].as_str())
                .collect();
            assert_eq!(
                lanes,
                HashSet::from(["q8_0", "q4_k"]),
                "{pkg} lanes mismatch"
            );
        }
        for (pkg, expected_lanes) in [
            ("hidream-o1", &["bf16", "int8"][..]),
            ("hunyuan-image-3", &["int8", "nvfp4", "w4a8"][..]),
            ("ideogram-4-6", &["int8", "fp8"][..]),
            ("sdxl", &["fp8", "int8", "w4a8"][..]),
        ] {
            let doc = find(pkg).expect("strassen builtin").interface_value();
            let lanes: HashSet<&str> = doc["recipes"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r["lane"].as_str())
                .collect();
            for lane in expected_lanes {
                assert!(
                    lanes.contains(*lane),
                    "{pkg} Strassen recipe lane {lane:?} must stay intact"
                );
            }
        }
    }

    #[test]
    fn force_bf16_components_are_not_quantized_in_builtin_recipes() {
        let ph3 = find("p-h3-image").expect("p-h3-image builtin");
        let ph3_doc = ph3.interface_value();
        let ph3_gen = ph3_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("p-h3-image/generate");
        let ph3_exp = ph3_gen["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["path"] == "generate.models.expander")
            .expect("p-h3-image/generate missing expander slot");
        assert_eq!(ph3_exp["on_demand"], true);
        assert_eq!(ph3_exp["needs"], "false");
        assert_eq!(ph3_exp["components"], serde_json::json!(["prompt_upsampler"]));

        let f3 = find("flux.3-klein").expect("flux.3-klein builtin");
        let f3_doc = f3.interface_value();
        for ep_name in ["generate", "generate_turbo", "image"] {
            let ep = f3_doc["functions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("flux.3-klein missing {ep_name}"));
            let exp_path = format!("{ep_name}.models.expander");
            let slot = ep["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["path"] == exp_path)
                .unwrap_or_else(|| panic!("flux.3-klein/{ep_name} missing expander slot"));
            assert_eq!(slot["on_demand"], true);
            assert_eq!(slot["needs"], "false");
            assert_eq!(
                slot["default"],
                "black-forest-labs/flux-3-klein-upsampler@0.2.0"
            );
        }

        let k6 = find("kandinsky-6").expect("kandinsky-6 builtin");
        let k6_doc = k6.interface_value();
        let k6_gen = k6_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("kandinsky-6/generate");
        assert_eq!(k6_gen["models"][0]["loras"], serde_json::json!(["transformer"]));
        let k6_up = k6_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "upscale")
            .expect("kandinsky-6/upscale");
        assert_eq!(
            k6_up["models"][0]["default"],
            "kandinskylab/kandinsky-6.0-vsr-2.0-distilled2steps@0.1.0"
        );
        let k6_scale = k6_up["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "resolution_scale")
            .expect("kandinsky-6/upscale missing resolution_scale");
        assert_eq!(k6_scale["default"], 2.25);

        for recipe in ph3_doc["recipes"].as_array().expect("recipes array") {
            let comps = recipe["plan"]["components"]
                .as_array()
                .expect("plan.components");
            assert!(
                !comps.iter().any(|c| c == "vae"),
                "p-h3-image recipe {} must not quantize force_bf16 vae",
                recipe["name"]
            );
            if let Some(include) = recipe["plan"]["include"].as_array() {
                assert!(
                    !include
                        .iter()
                        .filter_map(|p| p.as_str())
                        .any(|p| p.starts_with("vae.")),
                    "p-h3-image recipe {} must not include vae patterns",
                    recipe["name"]
                );
            }
        }
        assert_eq!(ph3.interface().recipes.len(), 3);

        let sdxl = find("sdxl").expect("sdxl builtin");
        let sdxl_doc = sdxl.interface_value();
        for recipe in sdxl_doc["recipes"].as_array().expect("recipes array") {
            let comps = recipe["plan"]["components"]
                .as_array()
                .expect("plan.components");
            assert!(
                !comps
                    .iter()
                    .any(|c| c == "text_encoder" || c == "text_encoder_2"),
                "sdxl recipe {} must not quantize force_bf16 CLIP encoders",
                recipe["name"]
            );
            if let Some(include) = recipe["plan"]["include"].as_array() {
                assert!(
                    !include.iter().filter_map(|p| p.as_str()).any(|p| {
                        p.starts_with("text_encoder.") || p.starts_with("text_encoder_2.")
                    }),
                    "sdxl recipe {} must not include CLIP patterns",
                    recipe["name"]
                );
            }
        }
        assert_eq!(sdxl.interface().recipes.len(), 3);

        let h3 = find("minimax-h3").expect("minimax-h3 builtin");
        let h3_doc = h3.interface_value();
        assert!(
            !h3_doc["recipes"]
                .as_array()
                .expect("recipes array")
                .iter()
                .any(|r| r["name"] == "upscaler_int8" || r["name"] == "w4a8"),
            "minimax-h3 must not declare upscaler_int8 (force_bf16) or retired w4a8 recipes"
        );
        assert_eq!(h3.interface().recipes.len(), 5);
    }

    #[test]
    fn qwen_llm_builtins_expose_optional_schema_field_on_ask() {
        for pkg in ["qwen4", "qwen3.6", "qwen3.5", "qwen3"] {
            let builtin = find(pkg).expect("qwen builtin");
            let interface = builtin.interface();
            let ask = interface
                .callables
                .iter()
                .find(|c| c.name == "ask")
                .unwrap_or_else(|| panic!("{pkg} missing ask entrypoint"));
            let schema_field = ask
                .field("schema")
                .unwrap_or_else(|| panic!("{pkg}/ask missing optional `schema` field"));
            assert_eq!(schema_field.wire, crate::interface::Wire::Optional);
            assert_eq!(schema_field.default, Some(serde_json::Value::Null));
            assert!(
                ask.result.fields.iter().any(|f| f.name == "texts"),
                "{pkg}/ask must preserve `texts` result field"
            );
        }
    }

    #[test]
    fn runtime_wiring_audit_builtins_expose_loras_masks_regions_camera_and_relayvsr_ratios() {
        // 1. FLUX.2 enables `transformer` LoRAs on all generation/edit/upscale entrypoints.
        let flux2 = find("flux-2").expect("flux-2 builtin");
        let flux2_iface = flux2.interface();
        assert!(flux2_iface.unavailable.is_empty());
        for ep_name in ["generate", "generate_turbo", "image", "upscale"] {
            let c = flux2_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("flux-2 missing {ep_name}"));
            let slot = c
                .models
                .iter()
                .find(|s| s.class == "Flux2")
                .unwrap_or_else(|| panic!("flux-2/{ep_name} missing Flux2 slot"));
            assert_eq!(
                slot.loras.as_deref(),
                Some(&["transformer".to_owned()][..]),
                "flux-2/{ep_name} must declare transformer LoRA support"
            );
        }

        // 2. Hy-Nomas exposes `camera_extrinsics` and `camera_wasd` alongside `transformer` LoRAs.
        let nomas = find("hy-nomas").expect("hy-nomas builtin");
        let nomas_iface = nomas.interface();
        assert!(nomas_iface.unavailable.is_empty());
        let nomas_gen = nomas_iface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .expect("hy-nomas/generate");
        assert!(nomas_gen.field("camera_extrinsics").is_some());
        assert!(nomas_gen.field("camera_wasd").is_some());
        assert_eq!(
            nomas_gen.models[0].loras.as_deref(),
            Some(&["transformer".to_owned()][..])
        );

        // 3. FLUX.3 Klein exposes `boxes`, `regions`, and `prompt_drafting` on generate/turbo/image.
        let klein = find("flux.3-klein").expect("flux.3-klein builtin");
        let klein_iface = klein.interface();
        assert!(klein_iface.unavailable.is_empty());
        for ep_name in ["generate", "generate_turbo", "image"] {
            let c = klein_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("flux.3-klein missing {ep_name}"));
            assert!(c.field("boxes").is_some(), "flux.3-klein/{ep_name} missing boxes");
            assert!(c.field("regions").is_some(), "flux.3-klein/{ep_name} missing regions");
            assert!(
                c.field("prompt_drafting").is_some(),
                "flux.3-klein/{ep_name} missing prompt_drafting"
            );
        }

        // 4. Fibo 2, Ideogram 4.6, Anima, Krea 2 expose optional `mask`.
        for (pkg, eps) in [
            ("fibo-2", &["generate", "generate_turbo", "image"][..]),
            ("ideogram-4-6", &["generate", "image"][..]),
            ("anima", &["generate", "image"][..]),
            ("krea-2", &["generate", "generate_turbo", "image"][..]),
        ] {
            let b = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let iface = b.interface();
            assert!(iface.unavailable.is_empty(), "{pkg} has unavailable callables");
            for ep_name in eps {
                let c = iface
                    .callables
                    .iter()
                    .find(|c| c.name == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing {ep_name}"));
                let mask = c
                    .field("mask")
                    .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing mask field"));
                assert_eq!(mask.wire, crate::interface::Wire::Optional);
                assert_eq!(mask.default, Some(serde_json::Value::Null));
            }
        }

        // 5. Ideogram 4.6 `image` supports up to 16 MP; MOSS-Image `image` exposes `regions` + 4 MP;
        //    Krea 2 `image` exposes `control` with active CEL `needs`.
        let ideo_doc = find("ideogram-4-6").unwrap().interface_value();
        let ideo_img = ideo_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "image")
            .unwrap();
        let ideo_mp = ideo_img["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .unwrap();
        assert_eq!(
            ideo_mp["type"],
            serde_json::json!({ "literal": [1, 2, 4, 8, 16] })
        );

        let moss_doc = find("moss-image").unwrap().interface_value();
        let moss_img = moss_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "image")
            .unwrap();
        let moss_mp = moss_img["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .unwrap();
        assert_eq!(moss_mp["type"], serde_json::json!({ "literal": [1, 2, 4] }));
        assert!(
            moss_img["request"]["fields"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f["name"] == "regions")
        );

        let krea_doc = find("krea-2").unwrap().interface_value();
        let krea_img = krea_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "image")
            .unwrap();
        for fname in ["image", "denoise", "control", "mask"] {
            assert!(
                krea_img["request"]["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|f| f["name"] == fname),
                "krea-2/image missing {fname}"
            );
        }
        for kind in ["depth", "pose", "lineart", "inpaint"] {
            let slot = krea_img["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["path"] == format!("image.models.{kind}"))
                .unwrap();
            assert_ne!(
                slot["needs"].as_str(),
                Some("false"),
                "krea-2/image {kind} slot must have active CEL needs"
            );
        }

        // 6. RelayVSR relaxes `aspect_ratio` from `allowed: ["16:9"]` to range 0.25..=4.
        let rvsr_doc = find("relayvsr").unwrap().interface_value();
        let rvsr_up = rvsr_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "upscale")
            .unwrap();
        let ar = rvsr_up["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "aspect_ratio")
            .unwrap();
        assert!(ar["extra"]["ratios"].get("allowed").is_none());
        assert_eq!(ar["extra"]["ratios"]["min"], serde_json::json!(0.25));
        assert_eq!(ar["extra"]["ratios"]["max"], serde_json::json!(4));
    }

    #[test]
    fn ltx25_builtin_exposes_loras_keyframes_a2vid_ic_lora_4k_dfr() {
        let builtin = find("ltx-2.5").expect("ltx-2.5 builtin");
        let parsed = builtin.interface_value();
        let entrypoints = parsed["functions"].as_array().expect("functions array");

        for ep_name in ["generate", "retake"] {
            let ep = entrypoints
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("missing entrypoint {ep_name}"));
            let models = ep["models"].as_array().unwrap();
            let model = models
                .iter()
                .find(|m| m["class"] == "Ltx25")
                .unwrap_or_else(|| panic!("{ep_name} missing Ltx25 model slot"));
            assert_eq!(model["loras"], serde_json::json!(["transformer"]));
            for companion in ["face_detector", "face_embedder", "face_swapper"] {
                let forbidden_path = format!("{ep_name}.models.{companion}");
                assert!(
                    !models.iter().any(|m| m["path"] == forbidden_path),
                    "{ep_name} must not duplicate face_identity slot {forbidden_path}"
                );
            }
        }

        let generate_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("generate entrypoint");
        let fields = generate_ep["request"]["fields"]
            .as_array()
            .expect("fields array");
        for name in ["last_frame", "audio_input", "video_input", "dfr"] {
            assert!(
                fields.iter().any(|f| f["name"] == name),
                "ltx-2.5 generate missing field {name}"
            );
        }
        let res_field = fields
            .iter()
            .find(|f| f["name"] == "resolution")
            .expect("resolution field");
        assert_eq!(
            res_field["type"]["literal"],
            serde_json::json!(["720p", "1080p", "4k"])
        );
        let dfr_field = fields
            .iter()
            .find(|f| f["name"] == "dfr")
            .expect("dfr field");
        assert_eq!(dfr_field["default"], false);
        let iface = builtin.interface();
        assert!(iface.callables.iter().any(|c| c.name == "generate"));
    }

    #[test]
    fn rgba_transparency_and_matting_builtins_expose_expected_fields() {
        // 1. birefnet exposes optional `output_mode` ("rgba"|"white"|"mask") + `output_format`.
        let biref = find("birefnet").expect("birefnet builtin");
        let biref_iface = biref.interface();
        let rb = biref_iface
            .callables
            .iter()
            .find(|c| c.name == "remove_background")
            .expect("birefnet/remove_background");
        assert!(rb.field("output_mode").is_some());
        assert!(rb.field("output_format").is_some());

        // 2. Owner decision (2026-12-23): qwen-image-2 omits the removed `transparent` toggle and
        //    registers it loudly in `retired_fields` on generate / generate_turbo / image.
        let qwen = find("qwen-image-2").expect("qwen-image-2 builtin");
        let qwen_iface = qwen.interface();
        assert!(
            qwen_iface
                .retired_fields
                .get("transparent")
                .is_some_and(|r| r.contains("birefnet")),
            "qwen-image-2 package must register retired `transparent` field"
        );
        for ep_name in ["generate", "generate_turbo", "image"] {
            let ep = qwen_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("qwen-image-2 missing {ep_name}"));
            assert!(
                ep.field("transparent").is_none(),
                "qwen-image-2/{ep_name} must not expose removed transparent field"
            );
            assert!(
                ep.retired_fields
                    .get("transparent")
                    .is_some_and(|r| r.contains("birefnet")),
                "qwen-image-2/{ep_name} must register retired transparent field"
            );
        }

        // 3. rmbg-3 builtin resolves by name/aliases/app and shares Fibo-2 family.
        let rmbg3 = find("rmbg-3").expect("rmbg-3 builtin");
        assert_eq!(rmbg3.package, "_/rmbg-3");
        assert_eq!(rmbg3.application, "rmbg_3:app");
        assert_eq!(rmbg3.model_family, Some("fibo-2"));
        for alias in ["rmbg3", "rmbg-3.0", "fibo-edit-rmbg"] {
            assert_eq!(find(alias).map(|b| b.package), Some("_/rmbg-3"));
        }
        assert_eq!(
            find_by_application("rmbg_3:app").map(|b| b.package),
            Some("_/rmbg-3")
        );
        let rmbg3_tool = tool_of("rmbg-3/remove_background").expect("rmbg-3 tool");
        assert!(rmbg3_tool.fields.iter().any(|f| f.field == "image"));
        assert!(rmbg3_tool.fields.iter().any(|f| f.field == "output_mode"));
        assert!(rmbg3_tool.fields.iter().any(|f| f.field == "output_format"));
    }

    #[test]
    fn prompt_bearing_builtins_use_prompt_and_retire_instructions_and_multibeat() {
        const FORBIDDEN_INPUT_FIELDS: &[&str] = &[
            "instructions",
            "summary",
            "beats",
            "soundscape",
            "music",
        ];

        let mut prompt_bearing_count = 0usize;
        for builtin in BUILTINS {
            let iface = builtin.interface();
            let mut has_prompt_entrypoint = false;

            for callable in &iface.callables {
                let callable_has_prompt = callable.request.fields.iter().any(|f| {
                    f.name != "negative_prompt"
                        && (matches!(f.ty.plain(), crate::interface::Type::Prompt(_))
                            || f.name == "prompt")
                });
                if callable_has_prompt {
                    has_prompt_entrypoint = true;
                }
                for field in &callable.request.fields {
                    assert!(
                        !FORBIDDEN_INPUT_FIELDS.contains(&field.name.as_str()),
                        "{}/{} must not declare retired field {:?}",
                        builtin.package,
                        callable.name,
                        field.name
                    );
                    for alias in field.aliases() {
                        assert!(
                            !matches!(alias, "instructions" | "prompt"),
                            "{}/{}.{} must not alias {:?}",
                            builtin.package,
                            callable.name,
                            field.name,
                            alias
                        );
                    }
                }
                if callable_has_prompt {
                    assert!(
                        callable.retired_fields.contains_key("instructions"),
                        "{}/{} prompt-bearing entrypoint must register `instructions` in retired_fields",
                        builtin.package,
                        callable.name
                    );
                }
            }

            if has_prompt_entrypoint {
                prompt_bearing_count += 1;
                assert!(
                    iface.retired_fields.contains_key("instructions"),
                    "{} prompt-bearing builtin must register `instructions` in retired_fields",
                    builtin.package
                );
                assert!(
                    retired_field_reason(builtin.package, "instructions").is_some(),
                    "{} retired_field_reason must refuse `instructions`",
                    builtin.package
                );
            }
        }
        assert!(prompt_bearing_count >= 22, "expected >=22 prompt-bearing builtins, got {prompt_bearing_count}");

        // MiniMax-H3 hard-cut: single `prompt` + `duration_s` and all 5 retired keys refused loudly.
        let h3 = find("minimax-h3").expect("minimax-h3 builtin");
        let h3_iface = h3.interface();
        for ep in ["generate", "edit"] {
            let callable = h3_iface
                .callables
                .iter()
                .find(|c| c.name == ep)
                .unwrap_or_else(|| panic!("minimax-h3 missing {ep}"));
            assert!(callable.field("prompt").is_some(), "minimax-h3/{ep} must declare `prompt`");
            assert!(callable.field("duration_s").is_some(), "minimax-h3/{ep} must declare `duration_s`");
            for retired in FORBIDDEN_INPUT_FIELDS {
                assert!(
                    callable.retired_fields.contains_key(*retired),
                    "minimax-h3/{ep} must register `{retired}` in retired_fields"
                );
                assert!(
                    retired_field_reason(&format!("minimax-h3/{ep}"), retired).is_some(),
                    "retired_field_reason must refuse `{retired}` on minimax-h3/{ep}"
                );
            }
        }
    }

    #[test]
    fn servable_matches_migrated_runtime_packages_and_refuses_unmigrated_upfront() {
        let mut expected_servable: Vec<&str> = SERVABLE_STRASSEN_PACKAGES
            .iter()
            .chain(SERVABLE_LLM_PACKAGES)
            .copied()
            .collect();
        expected_servable.sort_unstable();
        let mut actual_servable: Vec<&str> = BUILTINS
            .iter()
            .filter(|b| b.servable().is_ok())
            .map(|b| b.package)
            .collect();
        actual_servable.sort_unstable();
        assert_eq!(actual_servable, expected_servable);
        assert_eq!(actual_servable.len(), 10);

        for target in [
            "_/birefnet",
            "birefnet/remove_background",
            "_/flux.3-klein",
            "flux.3-klein/image",
            "flux-3-klein/generate",
            "_/qwen-image-2",
            "qwen-image-2/image",
            "_/minimax-h3",
            "minimax-h3/generate",
            "_/orbit",
            "orbit/orbit",
            "_/minimax-h3-image",
            "minimax-h3-image/generate",
            "_/p-h3-image",
            "p-h3-image/generate",
            "_/qwen3.5",
            "qwen3.5/ask",
            "_/qwen3",
            "qwen3/ask",
            "_/qwen4",
            "qwen4/ask",
            "qwen-4/caption",
            // Non-builtin / third-party packages are left for Engine to judge.
            "acme/custom-wasm/run",
        ] {
            assert_eq!(servable(target), Ok(()), "expected `{target}` to be servable");
        }

        // Unmigrated Strassen models removed during `#5423` (`cr-446` / GEMINI-NEXT-11) must
        // refuse upfront with `model_unmigrated` before renting a GPU or downloading weights.
        for (target, expected_pkg) in [
            ("_/sdxl", "_/sdxl"),
            ("sdxl/image", "_/sdxl"),
            ("_/flux-2", "_/flux-2"),
            ("flux-2/image", "_/flux-2"),
            ("_/ltx-2.5", "_/ltx-2.5"),
            ("ltx-2.5/generate", "_/ltx-2.5"),
            ("upscale-dat2/upscale", "_/upscale-models"),
            ("rmbg3/remove_background", "_/rmbg-3"),
        ] {
            let err = servable(target).expect_err(&format!("expected `{target}` to refuse"));
            assert_eq!(
                err,
                BuiltinUnavailable::Unmigrated {
                    package: expected_pkg,
                }
            );
            assert_eq!(err.code(), BuiltinUnavailable::UNMIGRATED_CODE);
        }

        // Unimplemented native LLMs keep refusing upfront with `llm_unavailable`.
        for target in ["_/qwen3.6", "qwen3.6/ask"] {
            let err = servable(target).expect_err(&format!("expected `{target}` to refuse"));
            assert_eq!(err, BuiltinUnavailable::Llm(LlmUnavailable));
            assert_eq!(err.code(), LlmUnavailable::CODE);
        }
    }

    #[test]
    fn builtin_schema_hashes_parse_describe_and_stamp_interface_value() {
        // GEMINI-NEXT-11 §4 #6: Built-in packages parse `cozy.describe/1` schema_hash entries
        // (normalizing package aliases & 0x prefixes), reject malformed/zero hashes, and stamp
        // `schema_hash` onto `cozy.package/1` functions while remaining publish-valid.
        let describe_json = serde_json::json!({
            "format": "cozy.describe/1",
            "packages": [
                {
                    "interface": {
                        "package": "flux-3-klein",
                        "functions": [
                            { "name": "image", "schema_hash": "0123456789abcdef" },
                            { "name": "upscale", "schema_hash": "0xFEDCBA9876543210" }
                        ]
                    }
                },
                {
                    "interface": {
                        "package": "flux-2",
                        "functions": [
                            { "name": "image", "schema_hash": "1122334455667788" }
                        ]
                    }
                }
            ]
        })
        .to_string();

        let entries = parse_describe_schema_hashes(&describe_json).expect("valid describe JSON");
        assert_eq!(
            entries,
            vec![
                ("_/flux.3-klein".to_owned(), "image".to_owned(), "0123456789abcdef".to_owned()),
                ("_/flux.3-klein".to_owned(), "upscale".to_owned(), "fedcba9876543210".to_owned()),
                ("_/flux-2".to_owned(), "image".to_owned(), "1122334455667788".to_owned()),
            ]
        );

        let lookup_map: BTreeMap<(String, String), String> = entries
            .into_iter()
            .map(|(pkg, ep, hash)| ((pkg, ep), hash))
            .collect();

        let klein = find("flux.3-klein").expect("flux.3-klein builtin");
        let mut manifest = klein.spec.to_package_manifest_json();
        stamp_interface_schema_hashes_with(&mut manifest, |pkg, ep| {
            lookup_map.get(&(pkg.to_owned(), ep.to_owned())).cloned()
        });
        let funcs = manifest["functions"].as_array().expect("functions array");
        let image_fn = funcs.iter().find(|f| f["name"] == "image").expect("image fn");
        let upscale_fn = funcs.iter().find(|f| f["name"] == "upscale").expect("upscale fn");
        assert_eq!(image_fn["schema_hash"], "0123456789abcdef");
        assert_eq!(upscale_fn["schema_hash"], "fedcba9876543210");
        crate::package_manifest::PackageManifest::validate_for_publish(&manifest)
            .expect("stamped built-in manifest must remain strict cozy.package/1 publish-valid");

        // Zero and non-hex hashes must be rejected loudly.
        let bad_zero = serde_json::json!({
            "format": "cozy.describe/1",
            "packages": [{
                "interface": {
                    "package": "_/flux-2",
                    "functions": [{ "name": "image", "schema_hash": "0000000000000000" }]
                }
            }]
        })
        .to_string();
        assert!(parse_describe_schema_hashes(&bad_zero).is_err());

        let bad_hex = serde_json::json!({
            "format": "cozy.describe/1",
            "packages": [{
                "interface": {
                    "package": "_/flux-2",
                    "functions": [{ "name": "image", "schema_hash": "not-a-hash" }]
                }
            }]
        })
        .to_string();
        assert!(parse_describe_schema_hashes(&bad_hex).is_err());
    }
}
