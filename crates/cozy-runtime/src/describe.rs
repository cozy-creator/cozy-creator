//! `--describe` (cr-426): every package this runtime's migrated `#[entrypoint]` crates serve,
//! read from their static declarations only. It starts no device and reads no weights,
//! environment or network.

use std::collections::BTreeSet;

use cozy_plugin_spec::ModelSpec;
use serde_json::{Value, json};
use strassen::author::OperationRegistry;

use crate::plugin_host::PluginRegistry;

pub(crate) const FORMAT: &str = "cozy.describe/1";

/// A package's `cozy.package/1` interface (what a `.wasm` `describe()` returns), enriched with
/// each registered `#[entrypoint]`'s wire compatibility `schema_hash` so `Engine::calls` verifies
/// caller/callee wire compatibility before admission, plus built-in lookup metadata.
fn entry(spec: &ModelSpec, operations: &OperationRegistry) -> Value {
    let mut interface = spec.to_package_manifest_json();
    let canonical = spec.canonical_package_name();
    if let Some(funcs) = interface.get_mut("functions").and_then(Value::as_array_mut) {
        for func in funcs {
            let Some(name) = func.get("name").and_then(Value::as_str).map(str::to_owned) else {
                continue;
            };
            let reg = operations
                .get(spec.id, &name)
                .or_else(|| operations.get(&canonical, &name));
            if let Some(reg) = reg
                && let Some(obj) = func.as_object_mut()
            {
                obj.insert(
                    "schema_hash".into(),
                    Value::String(format!("{:016x}", reg.schema_hash())),
                );
            }
        }
    }
    json!({
        "aliases": spec.aliases,
        "application": spec.application,
        "interface": interface,
        "revision": spec.revision,
        "updated_at": spec.updated_at,
    })
}

/// One JSON line describing every package `registry` serves, sorted by package id.
pub(crate) fn document(registry: &PluginRegistry) -> String {
    let mut packages: Vec<Value> = registry
        .packages()
        .into_iter()
        .map(|spec| entry(spec, registry.operations()))
        .collect();
    let seen: BTreeSet<String> = packages
        .iter()
        .filter_map(|p| p["interface"]["package"].as_str().map(str::to_owned))
        .collect();
    if !registry.operations().is_empty() {
        let op_doc = registry.operations().describe_document_json();
        if let Some(extra) = op_doc.get("packages").and_then(Value::as_array) {
            for pkg in extra {
                let id = pkg["interface"]["package"].as_str().unwrap_or("");
                if !seen.contains(id) {
                    packages.push(pkg.clone());
                }
            }
        }
    }
    packages.sort_by(|a, b| {
        let ka = a["interface"]["package"].as_str().unwrap_or("");
        let kb = b["interface"]["package"].as_str().unwrap_or("");
        ka.cmp(kb)
    });
    json!({ "format": FORMAT, "packages": packages }).to_string()
}

#[cfg(test)]
mod tests {
    use api::builtins::BuiltinRuntime;

    use super::*;

    #[test]
    fn describe_matches_registered_entrypoint_packages_and_stamps_wire_schema_hashes() {
        let registry = PluginRegistry::default_builtin();
        let described = document(&registry);
        let parsed: Value =
            serde_json::from_str(&described).expect("describe prints one JSON document");
        assert_eq!(parsed["format"], FORMAT);
        let packages = parsed["packages"].as_array().expect("packages array");
        assert!(
            !packages.is_empty(),
            "at least one built-in EntrypointPackage must be registered"
        );

        for (pkg_id, ops) in [
            ("_/flux.3-klein", &["generate", "generate_turbo", "image", "upscale"][..]),
            ("_/qwen3.5", &["ask", "caption", "write"][..]),
            ("_/qwen3", &["ask", "caption", "write"][..]),
        ] {
            let pkg_doc = packages
                .iter()
                .find(|p| p["interface"]["package"] == pkg_id)
                .unwrap_or_else(|| panic!("{pkg_id} must be described"));
            let funcs = pkg_doc["interface"]["functions"]
                .as_array()
                .expect("package functions");
            for &op in ops {
                let func = funcs
                    .iter()
                    .find(|f| f["name"] == op)
                    .unwrap_or_else(|| panic!("missing function {pkg_id}/{op} in describe output"));
                let hash = func["schema_hash"]
                    .as_str()
                    .expect("registered #[entrypoint] must stamp 16-hex schema_hash");
                assert_eq!(hash.len(), 16, "{pkg_id}/{op} schema_hash must be 16 hex chars");
                let reg = registry
                    .operations()
                    .get(pkg_id, op)
                    .expect("registered in OperationRegistry");
                assert_eq!(hash, format!("{:016x}", reg.schema_hash()));
            }
        }

        // Verify catalog parity for every built-in package registered in this runtime (ignoring
        // the newly stamped `schema_hash` field on registered `#[entrypoint]` functions).
        for got in packages {
            let pkg_id = got["interface"]["package"].as_str().expect("package id");
            let builtin = api::builtins::find(pkg_id)
                .unwrap_or_else(|| panic!("registered package {pkg_id} missing from CATALOG"));
            let mut got_without_hashes = got.clone();
            if let Some(funcs) = got_without_hashes["interface"]["functions"].as_array_mut() {
                for f in funcs {
                    if let Some(obj) = f.as_object_mut() {
                        obj.remove("schema_hash");
                    }
                }
            }
            let expected = json!({
                "aliases": builtin.aliases,
                "application": builtin.application,
                "interface": builtin.interface_value(),
                "revision": builtin.revision,
                "updated_at": builtin.updated_at,
            });
            assert_eq!(
                got_without_hashes.to_string(),
                expected.to_string(),
                "{pkg_id} description diverged from CATALOG"
            );
            let iface = builtin.interface_value();
            let family = iface["family"].as_str().expect("interface family");
            assert_eq!(
                builtin.runtime == BuiltinRuntime::Llm,
                family == "llm",
                "{pkg_id} runtime must follow family"
            );
            assert!(!builtin.tools().is_empty(), "{pkg_id} must declare tools");
        }
    }
}
