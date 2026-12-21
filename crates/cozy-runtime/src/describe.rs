//! `--describe` (cr-426): every package this runtime's model crates serve, read from their static
//! declarations only. It starts no device and reads no weights, environment or network.

use api::registry::DESCRIBE_FORMAT;
use cozy_plugin_spec::ModelSpec;
use serde_json::{Value, json};

use crate::plugin_host::PluginRegistry;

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
    json!({ "format": DESCRIBE_FORMAT, "packages": packages }).to_string()
}

#[cfg(test)]
mod tests {
    use api::builtins::BuiltinRuntime;
    use api::registry::Registry;

    use super::*;

    fn packages(document: &str) -> Vec<Value> {
        let parsed: Value = serde_json::from_str(document).expect("one JSON document");
        assert_eq!(parsed["format"], DESCRIBE_FORMAT);
        parsed["packages"]
            .as_array()
            .expect("packages array")
            .clone()
    }

    fn ids(list: &[Value]) -> Vec<String> {
        list.iter()
            .map(|p| p["interface"]["package"].to_string())
            .collect()
    }

    #[test]
    fn describe_is_byte_identical_to_the_catalog_projection() {
        let described = document(&PluginRegistry::default_builtin());
        let projected = api::builtins::described();
        let (got, want) = (packages(&described), packages(&projected));
        assert_eq!(
            ids(&got),
            ids(&want),
            "registered plugins must serve exactly CATALOG's packages"
        );
        for (got, want) in got.iter().zip(&want) {
            assert_eq!(
                got.to_string(),
                want.to_string(),
                "{} description differs",
                want["interface"]["package"]
            );
        }
        assert!(
            described == projected,
            "describe output must be byte-identical to the CATALOG projection"
        );

        // What the envelope leaves out must follow from the interface, as Hub cards already assume.
        let builtins = api::builtins::all();
        assert_eq!(builtins.len(), 27);
        for b in builtins {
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

        let registry =
            Registry::from_describe(&described, "0").expect("the engine accepts the description");
        assert_eq!(registry.packages.len(), builtins.len());
    }
}
