//! `--describe` (cr-426): every package this runtime's model crates serve, read from their static
//! declarations only. It starts no device and reads no weights, environment or network.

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
    let mut packages: Vec<Value> = registry.packages().into_iter().map(entry).collect();
    if !registry.operations().is_empty() {
        let op_doc = registry.operations().describe_document_json();
        if let Some(extra) = op_doc.get("packages").and_then(Value::as_array) {
            packages.extend(extra.iter().cloned());
        }
        packages.sort_by(|a, b| {
            let ka = a["interface"]["package"].as_str().unwrap_or("");
            let kb = b["interface"]["package"].as_str().unwrap_or("");
            ka.cmp(kb)
        });
    }
    json!({ "format": FORMAT, "packages": packages }).to_string()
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
}
