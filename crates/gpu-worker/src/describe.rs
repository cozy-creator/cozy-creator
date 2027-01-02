//! `--describe` (cr-426, `Codex #5423` item 2): every package this runtime's migrated
//! `#[entrypoint]` crates serve, verified against their single generated `OperationDescriptor`
//! so description and dispatch always agree on wire fields, output kind, and `schema_hash`.
//! Starts no device and reads no weights, environment, or network.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use cozy_plugin_spec::{ModelSpec, OutputKind};
use serde_json::{Value, json};
use strassen::author::{OperationDescriptor, OperationOutputKind, OperationRegistry};

use crate::plugin_host::PluginRegistry;

pub(crate) const FORMAT: &str = api::registry::DESCRIBE_FORMAT;

fn is_structured_text_output(desc: &OperationDescriptor) -> bool {
    if desc.output_kind != OperationOutputKind::Structured {
        return false;
    }
    let Some(fields) = desc.output_schema.get("fields").and_then(Value::as_array) else {
        return false;
    };
    fields.len() == 1
        && matches!(
            fields[0].get("name").and_then(Value::as_str),
            Some("text" | "texts")
        )
}

fn output_kind_matches(spec_output: OutputKind, desc: &OperationDescriptor) -> bool {
    match spec_output {
        OutputKind::Image => desc.output_kind == OperationOutputKind::Image,
        OutputKind::Video => desc.output_kind == OperationOutputKind::Video,
        OutputKind::Audio => desc.output_kind == OperationOutputKind::Audio,
        OutputKind::Text => {
            desc.output_kind == OperationOutputKind::Text || is_structured_text_output(desc)
        }
        OutputKind::Multi => matches!(
            desc.output_kind,
            OperationOutputKind::Json | OperationOutputKind::Structured
        ),
    }
}

fn is_host_weights_derive(ep: &cozy_plugin_spec::EntrypointSpec) -> bool {
    ep.name == "quantize"
        || !ep.weights_outputs.is_empty()
        || ep.emit_empty_weights_outputs
        || ep
            .module
            .is_some_and(|m| m.starts_with("cozy_runtime.derive.") || m.ends_with(".lanes"))
}

/// Verify that `spec` (catalog metadata) and `operations` (registered `#[entrypoint]` dispatch
/// descriptors) agree 1-for-1 on function names, wire input fields (`name`, `required`, `aliases`,
/// `default`), output kind, and single generated `schema_hash` (`Codex #5423` item 2).
///
/// Host-owned weights-derive entrypoints (e.g. `quantize`, dispatched directly by
/// `gpu_worker::quantize::execute`) are skipped because they are not model `#[entrypoint]`s.
///
/// Returns the verified map of `entrypoint_name -> OperationDescriptor` so `entry()` stamps the
/// exact single descriptor hash without ever pairing a drifting catalog projection with a
/// separately generated identity.
pub(crate) fn verify_spec_matches_operations(
    spec: &ModelSpec,
    operations: &OperationRegistry,
) -> Result<BTreeMap<String, OperationDescriptor>, String> {
    let canonical = spec.canonical_package_name();
    let mut verified = BTreeMap::new();
    let mut expected_names = BTreeSet::new();

    for ep in spec.entrypoints {
        if is_host_weights_derive(ep) {
            continue;
        }
        expected_names.insert(ep.name);
        let reg = operations
            .get(spec.id, ep.name)
            .or_else(|| operations.get(&canonical, ep.name))
            .ok_or_else(|| {
                format!(
                    "describe/dispatch mismatch for `{}`: spec entrypoint `{}` has no registered #[entrypoint]",
                    spec.id, ep.name
                )
            })?;
        let desc = (reg.descriptor)();
        let reg_hash = reg.schema_hash();
        if desc.schema_hash == 0 || desc.schema_hash != reg_hash {
            return Err(format!(
                "describe/dispatch mismatch for `{}.{}`: invalid or divergent schema_hash ({:#018x} vs {:#018x})",
                spec.id, ep.name, desc.schema_hash, reg_hash
            ));
        }
        if !output_kind_matches(ep.output, &desc) {
            return Err(format!(
                "describe/dispatch mismatch for `{}.{}`: spec output kind {:?} != #[entrypoint] output kind {:?}",
                spec.id, ep.name, ep.output, desc.output_kind
            ));
        }
        let desc_fields = desc
            .input_schema
            .get("fields")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                format!(
                    "describe/dispatch mismatch for `{}.{}`: #[entrypoint] input_schema is missing `fields` array",
                    spec.id, ep.name
                )
            })?;
        if ep.fields.len() != desc_fields.len() {
            return Err(format!(
                "describe/dispatch mismatch for `{}.{}`: spec declares {} input fields but #[entrypoint] declares {}",
                spec.id,
                ep.name,
                ep.fields.len(),
                desc_fields.len()
            ));
        }
        for (idx, (spec_f, desc_f)) in ep.fields.iter().zip(desc_fields.iter()).enumerate() {
            let desc_name = desc_f.get("name").and_then(Value::as_str).unwrap_or("");
            if spec_f.name != desc_name {
                return Err(format!(
                    "describe/dispatch mismatch for `{}.{}` field #{idx}: spec `{}` != #[entrypoint] `{desc_name}`",
                    spec.id, ep.name, spec_f.name
                ));
            }
            let desc_req = desc_f
                .get("required")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if spec_f.required != desc_req {
                return Err(format!(
                    "describe/dispatch mismatch for `{}.{}` field `{}`: spec required={} != #[entrypoint] required={desc_req}",
                    spec.id, ep.name, spec_f.name, spec_f.required
                ));
            }
            let spec_aliases: Vec<&str> = spec_f.aliases.to_vec();
            let desc_aliases: Vec<&str> = desc_f
                .get("aliases")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            if spec_aliases != desc_aliases {
                return Err(format!(
                    "describe/dispatch mismatch for `{}.{}` field `{}`: spec aliases {:?} != #[entrypoint] aliases {:?}",
                    spec.id, ep.name, spec_f.name, spec_aliases, desc_aliases
                ));
            }
            if let Some(raw_ty) = spec_f.type_json
                && let Ok(spec_ty) = serde_json::from_str::<Value>(raw_ty)
                && desc_f.get("type") != Some(&spec_ty)
            {
                return Err(format!(
                    "describe/dispatch mismatch for `{}.{}` field `{}`: spec type_json diverges from #[entrypoint]",
                    spec.id, ep.name, spec_f.name
                ));
            }
        }
        verified.insert(ep.name.to_owned(), desc);
    }

    // Reject orphaned #[entrypoint] registrations on this package missing from spec.
    for desc in operations.describe_all() {
        if (desc.package == spec.id || desc.package == canonical)
            && !expected_names.contains(desc.name)
        {
            return Err(format!(
                "describe/dispatch mismatch for `{}`: registered #[entrypoint] `{}` is absent from spec",
                spec.id, desc.name
            ));
        }
    }

    Ok(verified)
}

/// Build a package's `cozy.package/1` interface verified against its registered `#[entrypoint]`
/// descriptors, stamping the single verified 16-hex `schema_hash` shared by description, caller
/// `Operation` constants, and runtime dispatch.
pub(crate) fn interface(spec: &ModelSpec, operations: &OperationRegistry) -> Value {
    let verified = verify_spec_matches_operations(spec, operations)
        .unwrap_or_else(|e| panic!("fatal package descriptor divergence: {e}"));
    let mut interface = spec.to_package_manifest_json();
    interface["release"] = api::release().into();
    if let Some(funcs) = interface.get_mut("functions").and_then(Value::as_array_mut) {
        for func in funcs {
            let Some(name) = func.get("name").and_then(Value::as_str).map(str::to_owned) else {
                continue;
            };
            if spec.entrypoint(&name).is_some_and(is_host_weights_derive) {
                continue;
            }
            let desc = verified
                .get(&name)
                .unwrap_or_else(|| panic!("verified descriptor missing for `{}.{name}`", spec.id));
            if let Some(obj) = func.as_object_mut() {
                obj.insert(
                    "schema_hash".into(),
                    Value::String(format!("{:016x}", desc.schema_hash)),
                );
            }
        }
    }
    interface
}

fn entry(spec: &ModelSpec, operations: &OperationRegistry) -> Value {
    let interface = interface(spec, operations);
    json!({
        "aliases": spec.aliases,
        "application": spec.application,
        "interface": interface,
    })
}

/// Look up a registered built-in package's verified `schema_hash`-stamped `cozy.package/1`
/// interface by `module:attribute` application string (`flux_3_klein:app`, `h3:app`, etc.).
pub(crate) fn interface_for_application(
    registry: &PluginRegistry,
    application: &str,
) -> Option<Value> {
    let trimmed = application.trim();
    if !trimmed.contains(':') {
        return None;
    }
    let spec = registry
        .packages()
        .into_iter()
        .find(|spec| spec.application.eq_ignore_ascii_case(trimmed))?;
    Some(interface(spec, registry.operations()))
}

/// Cached [`api::registry::Registry`] built once from [`PluginRegistry::default_builtin`]
/// with every registered `#[entrypoint]`'s verified 16-hex `schema_hash` intact.
pub(crate) fn default_registry() -> &'static api::registry::Registry {
    static REGISTRY: OnceLock<api::registry::Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let builtin = PluginRegistry::default_builtin();
        let doc = document(&builtin);
        api::registry::Registry::from_describe(&doc, "in-process")
            .expect("built-in describe document must parse cleanly into api::registry::Registry")
    })
}

/// Collect all verified `(canonical_package, entrypoint_name, 16-hex schema_hash)` triples
/// from `registry` using the single generated `OperationDescriptor::schema_hash` source of truth.
pub(crate) fn schema_hashes(registry: &PluginRegistry) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for spec in registry.packages() {
        let verified = verify_spec_matches_operations(spec, registry.operations())
            .unwrap_or_else(|e| panic!("fatal package descriptor divergence: {e}"));
        let canonical = spec.canonical_package_name();
        for (name, desc) in verified {
            let key = (canonical.clone(), name.clone());
            if seen.insert(key) {
                out.push((
                    canonical.clone(),
                    name,
                    format!("{:016x}", desc.schema_hash),
                ));
            }
        }
    }
    for desc in registry.operations().describe_all() {
        let canonical = if desc.package.contains('/') {
            desc.package.to_owned()
        } else {
            format!("_/{}", desc.package)
        };
        let key = (canonical.clone(), desc.name.to_owned());
        if desc.schema_hash != 0 && seen.insert(key) {
            out.push((
                canonical,
                desc.name.to_owned(),
                format!("{:016x}", desc.schema_hash),
            ));
        }
    }
    out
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
    use cozy_plugin_spec::{ModelInputs as _, PromptingSpec, RuntimeKind, entrypoint_spec};
    use strassen::prelude::{Image, ModelInputs, Request, entrypoint};

    use super::*;

    #[test]
    fn describe_matches_registered_entrypoint_packages_and_shares_single_schema_hash() {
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

        let klein = packages
            .iter()
            .find(|p| p["interface"]["package"] == "_/flux.3-klein")
            .expect("_/flux.3-klein must be described");
        let klein_funcs = klein["interface"]["functions"]
            .as_array()
            .expect("klein functions");
        let expected_ops: [(&str, u64); 4] = [
            ("generate", flux_3_klein::GENERATE.schema_hash()),
            ("generate_turbo", flux_3_klein::GENERATE_TURBO.schema_hash()),
            ("image", flux_3_klein::IMAGE.schema_hash()),
            ("upscale", flux_3_klein::UPSCALE.schema_hash()),
        ];
        for (op, caller_hash) in expected_ops {
            let func = klein_funcs
                .iter()
                .find(|f| f["name"] == op)
                .unwrap_or_else(|| panic!("missing function {op} in describe output"));
            let hash = func["schema_hash"]
                .as_str()
                .expect("registered #[entrypoint] must stamp 16-hex schema_hash");
            assert_eq!(hash.len(), 16, "{op} schema_hash must be 16 hex chars");
            let reg = registry
                .operations()
                .get("_/flux.3-klein", op)
                .expect("registered in OperationRegistry");
            let desc = (reg.descriptor)();
            // Description, OperationRegistry dispatch, and caller Operation constant ALL agree!
            assert_eq!(desc.schema_hash, reg.schema_hash());
            assert_eq!(desc.schema_hash, caller_hash);
            assert_eq!(hash, format!("{:016x}", caller_hash));
        }

        for (pkg_id, ops) in [
            ("_/birefnet", &["remove_background"][..]),
            ("_/ideogram-4-6", &["generate", "image"][..]),
            ("_/ltx-2.5", &["generate"][..]),
            ("_/magi-2", &["generate"][..]),
            ("_/magi-2-preview", &["generate"][..]),
            ("_/qwen-image-2", &["generate", "generate_turbo", "image", "upscale"][..]),
            ("_/sam3", &["segment"][..]),
            ("_/qwen3.5", &["ask", "caption", "write"][..]),
            ("_/qwen3", &["ask", "caption", "write"][..]),
            ("_/qwen4", &["ask", "caption", "write"][..]),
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
        // the newly stamped `schema_hash` field on registered `#[entrypoint]` functions), AND
        // verify `builtin_schema_hashes()` publishes the exact same `schema_hash`es onto
        // `api::builtins::BuiltinPackage::interface_value()` (`GEMINI-NEXT-11` §4 #6).
        let published = api::builtins::register_schema_hashes(crate::builtin_schema_hashes());
        assert!(published > 0, "builtin_schema_hashes must register built-in ops");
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
            let mut manifest = builtin.spec.to_package_manifest_json();
            manifest["release"] = api::release().into();
            let expected_catalog = json!({
                "aliases": builtin.aliases,
                "application": builtin.application,
                "interface": manifest,
            });
            assert_eq!(
                got_without_hashes.to_string(),
                expected_catalog.to_string(),
                "{pkg_id} description diverged from CATALOG"
            );
            let iface = builtin.interface_value();
            assert_eq!(
                got["interface"], iface,
                "{pkg_id} BuiltinPackage::interface_value() must publish exact OperationDescriptor schema_hash"
            );
            let family = iface["family"].as_str().expect("interface family");
            assert_eq!(
                builtin.runtime == BuiltinRuntime::Llm,
                family == "llm",
                "{pkg_id} runtime must follow family"
            );
            if builtin.spec.slots.is_empty() && builtin.spec.canvas.is_none() {
                assert!(builtin.interface().callables.iter().any(|c| !c.internal && !c.calls.is_empty()));
            } else if pkg_id == "_/sam3" {
                assert!(builtin.tools().is_empty(), "no box is made by it");
            } else {
                assert!(!builtin.tools().is_empty(), "{pkg_id} must declare tools");
            }
        }

        // Verify the single `api::registry::Registry::from_describe` parser against all 16
        // migrated built-in packages registered in `PluginRegistry::default_builtin()` (cr-426).
        let digest = format!("sha256:{}", "c".repeat(64));
        let reg_a = api::registry::Registry::from_describe(&described, &digest)
            .expect("built-in describe document must parse cleanly into api::registry::Registry");
        let described_again = document(&registry);
        assert_eq!(described, described_again, "describe output must be byte-stable");
        let reg_b = api::registry::Registry::from_describe(&described_again, &digest).unwrap();
        assert_eq!(
            serde_json::to_string(&reg_a).unwrap(),
            serde_json::to_string(&reg_b).unwrap(),
            "parsed api::registry::Registry JSON must be byte-stable"
        );
        let reg_ids: Vec<&str> = reg_a.packages.iter().map(|e| e.package.as_str()).collect();
        let expected_ids: Vec<&str> = registry.packages().into_iter().map(|s| s.id).collect();
        assert_eq!(reg_ids, expected_ids);
        assert_eq!(reg_ids.len(), 19);
        for entry in &reg_a.packages {
            assert_eq!(entry.source, api::registry::Source::Builtin { digest: digest.clone() });
            for (pkg_id, op, hash) in entry.schema_hashes() {
                let op_reg = registry
                    .operations()
                    .get(&pkg_id, &op)
                    .unwrap_or_else(|| panic!("missing op {pkg_id}/{op} in OperationRegistry"));
                assert_eq!(hash, format!("{:016x}", op_reg.schema_hash()));
            }
        }
        assert_eq!(
            reg_a.find("flux-3-klein").map(|e| e.package.as_str()),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            reg_a.find("relay-vsr").map(|e| e.package.as_str()),
            Some("_/relayvsr")
        );
        assert_eq!(
            reg_a.find("seedvr2-7b").map(|e| e.package.as_str()),
            Some("_/seedvr2")
        );
        assert_eq!(
            reg_a.find_by_application("h3:app").map(|e| e.package.as_str()),
            Some("_/minimax-h3")
        );
        assert!(reg_a.find_by_application("qwen4:app").unwrap().is_llm());
    }

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "render")]
    struct SpecInputsA {
        prompt: String,
    }

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "render")]
    struct EntrypointInputsB {
        prompt: String,
        steps: u32,
    }

    #[entrypoint(package = "_/drift-probe")]
    async fn render(_req: &mut Request<'_>, _args: EntrypointInputsB) -> strassen::AuthorResult<Image> {
        Err(strassen::AuthorError::Unsupported {
            op: "render".into(),
            detail: "stub".into(),
        })
    }

    #[test]
    fn verify_spec_matches_operations_rejects_divergent_catalog_projection() {
        static DRIFT_EPS: &[cozy_plugin_spec::EntrypointSpec] =
            &[entrypoint_spec::<SpecInputsA>(OutputKind::Image)];
        static DRIFT_SPEC: ModelSpec = ModelSpec {
            id: "_/drift-probe",
            aliases: &[],
            title: "Drift Probe",
            summary: "Divergent spec negative control",
            runtime: RuntimeKind::Strassen,
            family: "drift-probe",
            application: "drift_probe:app",
            entrypoints: DRIFT_EPS,
            slots: &[],
            parallel_degrees: &[1],
            canvas: None,
            prompting: PromptingSpec::NONE,
            prompt_guide: None,
            recipes: &[],
            retired_fields: &[],
            capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
        };
        let mut ops = OperationRegistry::new();
        ops.register(&RENDER_REGISTRATION).unwrap();
        let err = verify_spec_matches_operations(&DRIFT_SPEC, &ops)
            .expect_err("drifting catalog spec MUST be rejected instead of stamped with mismatched hash");
        assert!(
            err.contains("describe/dispatch mismatch"),
            "unexpected error: {err}"
        );
    }
}
