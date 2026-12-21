//! `--describe` (cr-426): every package this runtime's model crates serve, read from their static
//! declarations only. It starts no device and reads no weights, environment or network.

use std::sync::OnceLock;

use cozy_plugin_spec::ModelSpec;
use serde_json::{Value, json};

use crate::plugin_host::PluginRegistry;

pub(crate) const FORMAT: &str = "cozy.describe/1";

/// A package's `cozy.package/1` interface (what a `.wasm` `describe()` returns), plus the
/// built-in facts it lacks: lookup aliases, the worker application and card tie-breakers.
fn entry(spec: &ModelSpec) -> Value {
    json!({
        "aliases": spec.aliases,
        "application": spec.application,
        "interface": spec.to_package_manifest_json(),
        "revision": spec.revision,
        "updated_at": spec.updated_at,
    })
}

/// One JSON line describing every package `registry` serves, sorted by package id.
pub(crate) fn document(registry: &PluginRegistry) -> String {
    let packages: Vec<Value> = registry.packages().into_iter().map(entry).collect();
    json!({ "format": FORMAT, "packages": packages }).to_string()
}

/// Every package this runtime serves, sorted by id.
pub(crate) fn packages() -> &'static [&'static ModelSpec] {
    static PACKAGES: OnceLock<Vec<&'static ModelSpec>> = OnceLock::new();
    PACKAGES.get_or_init(|| PluginRegistry::default_builtin().packages())
}

/// A served package by canonical name, short name, versioned ref or alias.
pub(crate) fn by_name(name: &str) -> Option<&'static ModelSpec> {
    packages()
        .iter()
        .copied()
        .find(|spec| spec.matches_id(name))
}

/// A served package by worker application (`flux_2:app`); only `module:attribute` strings match.
pub(crate) fn by_application(application: &str) -> Option<&'static ModelSpec> {
    let wanted = application.trim();
    if !wanted.contains(':') {
        return None;
    }
    packages()
        .iter()
        .copied()
        .find(|spec| spec.application.eq_ignore_ascii_case(wanted))
}

#[cfg(test)]
mod tests {
    use api::builtins::BuiltinRuntime;

    use super::*;

    #[test]
    fn describe_is_byte_identical_to_the_catalog_projection() {
        let mut builtins: Vec<_> = api::builtins::all().iter().collect();
        builtins.sort_by_key(|b| b.package);
        assert_eq!(builtins.len(), 27);
        let projection: Vec<Value> = builtins
            .iter()
            .map(|b| {
                json!({
                    "aliases": b.aliases,
                    "application": b.application,
                    "interface": b.interface_value(),
                    "revision": b.revision,
                    "updated_at": b.updated_at,
                })
            })
            .collect();

        let described = document(&PluginRegistry::default_builtin());
        let parsed: Value =
            serde_json::from_str(&described).expect("describe prints one JSON document");
        assert_eq!(parsed["format"], FORMAT);
        let packages = parsed["packages"].as_array().expect("packages array");
        fn ids(list: &[Value]) -> Vec<String> {
            list.iter()
                .map(|p| p["interface"]["package"].to_string())
                .collect()
        }
        assert_eq!(
            ids(packages),
            ids(&projection),
            "registered plugins must serve exactly CATALOG's packages"
        );
        for (got, want) in packages.iter().zip(&projection) {
            assert_eq!(
                got.to_string(),
                want.to_string(),
                "{} description differs",
                want["interface"]["package"]
            );
        }
        let expected = json!({ "format": FORMAT, "packages": projection }).to_string();
        assert!(
            described == expected,
            "describe output must be byte-identical to the CATALOG projection"
        );

        // What the envelope leaves out must follow from the interface, as Hub cards already assume.
        for b in &builtins {
            let interface = b.interface_value();
            let family = interface["family"].as_str().expect("interface family");
            assert_eq!(
                b.runtime == BuiltinRuntime::Llm,
                family == "llm",
                "{} runtime must follow family",
                b.package
            );
            if b.runtime == BuiltinRuntime::Strassen {
                assert_eq!(b.model_family, Some(family), "{} model family", b.package);
            }
            assert!(
                !b.tools().is_empty(),
                "{} must declare at least one tool",
                b.package
            );
        }
    }

    #[test]
    fn runtime_lookups_resolve_every_name_as_builtins_does() {
        for b in api::builtins::all() {
            let mut names: Vec<String> = b.aliases.iter().map(|a| (*a).to_owned()).collect();
            names.push(b.shown());
            names.push(format!("{}@{}", b.package.to_ascii_uppercase(), b.release));
            for name in &names {
                assert_eq!(by_name(name).map(|s| s.id), Some(b.package), "{name}");
            }
            assert_eq!(by_application(b.application).map(|s| s.id), Some(b.package));
            let upper = b.application.to_ascii_uppercase();
            assert_eq!(by_application(&upper).map(|s| s.id), Some(b.package));
        }
        assert!(by_name("nonexistent-model").is_none());
        assert!(by_application("flux_2").is_none());
    }
}
