//! Application resolution has no authority to choose code from a checkpoint.
use api::{builtins, interface::application, package_manifest::PackageManifest};
use serde_json::{Value, json};

fn renamed(original: &str, package: &str) -> Value {
    let mut card = builtins::find(original).unwrap().interface_value();
    card["package"] = json!(package);
    card
}

#[test]
fn renamed_klein_uses_the_same_application_across_releases() {
    let mut card = renamed("_/flux.3-klein", "_/klein-preview");
    for release in ["0.13.2", "1.0.1"] {
        card["release"] = json!(release);
        PackageManifest::validate_for_publish(&card).unwrap();
        assert_eq!(application(&card), Some("flux_3_klein:app"));
    }
}

/// It isn't installed, but one that's here runs (cl-978).
#[test]
fn a_renamed_package_that_asks_for_a_newer_cozy_still_has_its_application() {
    let mut card = renamed("_/flux.3-klein", "_/klein-preview");
    card["cozy"] = json!(">=9999.0.0");
    assert_eq!(application(&card), Some("flux_3_klein:app"));
    assert_eq!(api::interface::lacked_cozy(&card).as_deref(), Some("Cozy 9999.0.0 or newer"));
}

#[test]
fn separate_recipe_package_selects_the_same_native_converter() {
    let card = json!({
        "format": "cozy.package/1", "family":"p-h3-image", "cozy":">=0.29.0",
        "package":"acme/ph3-conversions", "release":"1.0.0",
        "functions":[{
            "name":"quantize","accelerator":false,
            "models":[{"slot":"source","class":"Model","weights":true,"required":true}],
            "weights_outputs":[{"output_id":"int8"}],"result":{"input":"model"},
            "request":{"fields":[{"name":"lane","type":"str"},{"name":"package","type":"str"},
                       {"name":"release","type":"str"},{"name":"recipe","type":"str","default":"","wire":"optional"}]}
        }],
        "recipes":[{"name":"int8","lane":"int8","model":{"class":"PH3Image","component_use":{"denoise":["transformer"]}},
                    "plan":{"kind":"quantization","encoding":"int8.convrot","components":["transformer"],
                    "include":["transformer.transformer_blocks.*.attn.*.weight"]}}]
    });
    PackageManifest::validate_for_publish(&card).unwrap();
    assert_eq!(application(&card), Some("p_h3_image:app"));
    assert!(!builtins::is_builtin("acme/ph3-conversions"));
}

#[test]
fn no_guess_for_ambiguous_unknown_or_ineligible_native_implementations() {
    for original in ["_/orbit", "_/minimax-h3", "_/qwen3"] {
        assert_eq!(application(&renamed(original, "acme/preview")), None);
    }
    let base = renamed("_/flux.3-klein", "_/klein-preview");
    for (key, value) in [
        ("format", "cozy.package/2"),
        ("format", "cozy.package.interface/1"),
        ("package", "klein-preview"),
        ("package", "acme/a/b"),
        ("package", "acme/A"),
        ("package", "acme/x@1.0.0"),
        ("family", "unknown"),
        ("family", "llm"),
        ("family", " flux3-klein "),
        ("release", "broken"),
        ("application", "legacy:app"),
    ] {
        let mut doc = base.clone();
        doc[key] = json!(value);
        assert_eq!(application(&doc), None, "{key}={value}");
    }
    let mut mixed = base.clone();
    mixed["module"] = json!({});
    assert_eq!(application(&mixed), None);
    let mut untrusted = base;
    untrusted["kernels"] = json!([{"name":"foreign"}]);
    assert_eq!(application(&untrusted), None);
}

#[test]
fn conflicting_declarations_never_select_a_different_native_executor() {
    let mismatched = renamed("_/flux.3-klein", "_/qwen-image-2");
    assert_eq!(application(&mismatched), None);
    let base = renamed("_/flux.3-klein", "acme/preview");
    for (path, value) in [
        ("/functions/0/name", json!("unknown")),
        ("/functions/0/module", json!("other")),
        ("/functions/0/export", json!("other")),
        ("/functions/0/models/0/class", json!("Other")),
        ("/functions/0/models", json!([])),
        ("/functions/0/request/fields/0/name", json!("bogus_field")),
        ("/functions/0/request/fields/0/type", json!("int")),
        ("/functions", json!([])),
    ] {
        let mut doc = base.clone();
        *doc.pointer_mut(path).unwrap() = value;
        assert_eq!(application(&doc), None, "{path}");
    }
}

#[test]
fn preserve_old_only_application_and_module_routing() {
    assert_eq!(
        application(&json!({"schema":"cozy.package.interface/1","application":"original:app"})),
        Some("original:app")
    );
    assert_eq!(
        application(&json!({"package":"_/flux-3-klein"})),
        Some("flux_3_klein:app")
    );
    let mut module = json!({"format":"cozy.package/1","package":"_/flux.3-klein","module":{"world":"cozy:package@0.3.0"}});
    assert_eq!(application(&module), Some("wasm:app"));
    module["family"] = json!("flux3-klein");
    assert_eq!(application(&module), None);
    for b in builtins::all() {
        assert_eq!(
            application(&b.interface_value()),
            Some(b.application),
            "{}",
            b.package
        );
    }
}

#[test]
fn renamed_package_cannot_drop_the_native_transformer() {
    for original in ["_/flux.3-klein", "_/qwen-image-2"] {
        let mut doc = renamed(original, "acme/renamed");
        let idx = doc["functions"][0]["models"]
            .as_array()
            .unwrap()
            .iter()
            .position(|m| m["slot"] == "model")
            .unwrap_or_else(|| panic!("{original} missing model slot"));
        let slot = &mut doc["functions"][0]["models"][idx];
        assert_eq!(slot["slot"], "model");
        slot["components"] = json!(["vae"]);
        assert_eq!(application(&doc), None, "{original}");

        doc["functions"][0]["models"][idx]["components"] = json!(["transformer"]);
        assert!(application(&doc).is_some());

        // Fetching the whole checkpoint is valid, as is a compatible superset.
        doc["functions"][0]["models"][idx]["components"] = json!([]);
        assert!(application(&doc).is_some());
        doc["functions"][0]["models"][idx]["components"] = json!(["vae", "transformer", "text_encoder"]);
        assert!(application(&doc).is_some());

        let slot = doc["functions"][0]["models"][idx].as_object_mut().unwrap();
        slot.remove("components");
        slot.insert("component_use".into(), json!({"decode":["vae"]}));
        assert_eq!(application(&doc), None, "{original}");
    }
}

#[test]
fn renamed_checkpoints_keep_the_component_the_native_function_reads() {
    let mut accepted = Vec::new();
    for (package, function, name, component) in [
        ("_/flux.3-klein", "generate", "model", "transformer"),
        ("_/flux.3-klein", "image", "full", "transformer"),
        ("_/qwen-image-2", "generate", "model", "transformer"),
        ("_/minimax-h3-image", "generate", "model", "transformer"),
        ("_/p-h3-image", "generate", "model", "transformer"),
    ] {
        let mut doc = renamed(package, "acme/preview");
        doc["functions"].as_array_mut().unwrap().retain(|f| f["name"] == function);
        let app = builtins::find(package).unwrap().application;
        assert_eq!(application(&doc), Some(app), "{package}/{function}");
        let index = doc["functions"][0]["models"]
            .as_array().unwrap().iter().position(|m| m["slot"] == name).unwrap();
        for projection in [json!([]), json!([component]), json!(["vae", component])] {
            doc["functions"][0]["models"][index]["components"] = projection;
            assert_eq!(application(&doc), Some(app), "{package}/{function}.{name}");
        }
        doc["functions"][0]["models"][index]["components"] = json!(["vae"]);
        if application(&doc).is_some() {
            accepted.push(format!("{package}/{function}.{name} explicit"));
        }
        let slot = doc["functions"][0]["models"][index].as_object_mut().unwrap();
        slot.remove("components");
        slot.insert("component_use".into(), json!({"decode":["vae"]}));
        if application(&doc).is_some() {
            accepted.push(format!("{package}/{function}.{name} implicit"));
        }
        doc["functions"][0]["models"][index]["components"] = Value::Null;
        if application(&doc).is_some() {
            accepted.push(format!("{package}/{function}.{name} null"));
        }
        doc["functions"][0]["models"][index]["components"] = json!([]);
        assert_eq!(application(&doc), Some(app), "[] fetches the whole checkpoint");
    }
    assert!(accepted.is_empty(), "accepted VAE-only native slots: {accepted:?}");
}
