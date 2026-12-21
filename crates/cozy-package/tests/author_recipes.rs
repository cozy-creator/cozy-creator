#![cfg(feature = "author")]

use api::interface::{Interface, RECIPES};
use cozy_package::author::{BuildError, BuildInput, BuildOutput, compile_cozy_toml};
use serde_json::{Value, json};

fn build(config: &Value) -> Result<BuildOutput, BuildError> {
    compile_cozy_toml(BuildInput {
        cozy_toml: toml::to_string(config).unwrap(),
        ..Default::default()
    })
}

fn package() -> Value {
    toml::from_str(include_str!("../examples/quantization/cozy.toml")).unwrap()
}

#[test]
fn authored_recipe_survives_in_canonical_bytes_and_hash() {
    let mut doc = package();
    let one = compile_cozy_toml(BuildInput {
        cozy_toml: include_str!("../examples/quantization/cozy.toml").into(),
        ..Default::default()
    })
    .unwrap();
    let two = build(&doc).unwrap();
    assert_eq!(one.manifest_json, two.manifest_json);
    assert_eq!(one.manifest_sha256, two.manifest_sha256);
    let raw: Value = serde_json::from_str(&one.manifest_json).unwrap();
    assert_eq!(raw["recipes"], doc["recipes"]);
    assert_eq!(
        one.manifest.recipes,
        doc["recipes"].as_array().unwrap().clone()
    );
    let parsed = Interface::parse(&raw).unwrap();
    assert!(parsed.runs_recipes(&parsed.callables[0]));
    assert!(parsed.recipes[0].reads(&["transformer".into()]));
    doc["recipes"][0]["plan"]["encodings"]
        .as_array_mut()
        .unwrap()
        .reverse();
    assert_ne!(build(&doc).unwrap().manifest_sha256, one.manifest_sha256);
}

#[test]
fn no_recipes_keeps_the_original_manifest_shape() {
    let mut doc = package();
    doc.as_object_mut().unwrap().remove("recipes");
    let old = build(&doc).unwrap();
    assert!(!old.manifest_json.contains("\"recipes\":"));
    doc["recipes"] = json!([]);
    assert_eq!(old.manifest_json, build(&doc).unwrap().manifest_json);
}

#[test]
fn all_builtin_recipe_variants_round_trip_through_toml() {
    let mut same_lane_alternatives = false;
    let mut kinds = std::collections::BTreeSet::new();
    let mut calibrated = false;
    for builtin in api::builtins::all() {
        let manifest = builtin.interface_value();
        let Some(recipes) = manifest["recipes"].as_array().filter(|r| !r.is_empty()) else {
            continue;
        };
        let quantize = manifest["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == RECIPES)
            .unwrap();
        let result = build(&json!({
            "package": {"name":manifest["package"],"version":manifest["release"],"family":manifest["family"]},
            "functions": [quantize],
            "recipes":recipes
        })).unwrap_or_else(|e| panic!("{}: {e}", builtin.package));
        assert_eq!(&result.manifest.recipes, recipes, "{}", builtin.package);
        let mut lanes = std::collections::BTreeSet::new();
        for r in recipes {
            same_lane_alternatives |= !lanes.insert(r["lane"].as_str().unwrap());
            calibrated |= r["calibrate"].is_string();
            kinds.insert(r["plan"]["kind"].as_str().unwrap().to_owned());
        }
    }
    assert!(same_lane_alternatives && calibrated);
    for kind in ["quantization", "derivation", "selection"] {
        assert!(kinds.contains(kind));
    }
}

#[test]
fn duplicate_recipe_selection_is_an_error() {
    let mut doc = package();
    let recipe = doc["recipes"][0].clone();
    doc["recipes"].as_array_mut().unwrap().push(recipe);
    assert!(build(&doc).unwrap_err().to_string().contains("duplicate"));
}

#[test]
fn malformed_recipe_or_unbound_target_cannot_disappear() {
    for (path, value) in [
        ("/functions/0/name", json!("something_else")),
        ("/functions/0/models/0/weights", json!(false)),
        ("/functions/0/models/0/slot", json!("missing_source")),
        ("/functions/0/request/fields/0/type", json!("int")),
        ("/functions/0/weights_outputs/0/output_id", json!("fp8")),
        ("/recipes/0/name", json!("")),
        ("/recipes/0/name", json!("bad=name")),
        ("/recipes/0/model/class", json!(" ")),
        ("/recipes/0/model/component_use/denoise", json!([""])),
        ("/recipes/0/plan/encoding", json!("")),
        ("/recipes/0/plan/include", json!("*.weight")),
        ("/recipes/0/plan/encodings/0/pattern", json!("")),
        ("/recipes/0/plan/components", json!([false])),
        ("/recipes/0/plan/kind", json!("not-a-plan")),
    ] {
        let mut doc = package();
        *doc.pointer_mut(path).unwrap() = value;
        assert!(build(&doc).is_err(), "accepted {path}");
    }
    let mut doc = package();
    doc["recipes"][0]["plan"]["exlude"] = json!(["*.weight"]);
    assert!(build(&doc).is_err(), "dropped misspelled exclusion");
    let mut doc = package();
    doc["recipes"][0]["calibrate"] = json!("flux2:calibrate");
    assert!(
        build(&doc)
            .unwrap_err()
            .to_string()
            .contains("calibration slot")
    );
    let mut doc = package();
    doc["recipes"][0]["model"]["component_uses"] = json!({});
    assert!(build(&doc).is_err());
    let mut doc = package();
    doc["functions"][0]["weights_outputs"] = json!([{"output_id":"int8"}, {"output_id":"int8"}]);
    assert!(build(&doc).unwrap_err().to_string().contains("duplicate"));
}
