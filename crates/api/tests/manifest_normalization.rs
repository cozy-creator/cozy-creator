use api::interface::{self, Interface, PackageManifest};
use serde_json::{Value, json};

fn manifest(function: Value) -> Value {
    json!({"format":"cozy.package/1","package":"_/flux-2","release":"0.14.0","cozy":">=0.29.0",
        "family":"flux2","summary":"Probe","functions":[function]})
}

#[test]
fn equivalent_field_and_slot_spellings() {
    let fields = json!([{"name":"strength","type":"float","extension":123}]);
    for (a, b) in [(true, false), (false, true), (true, true)] {
        let mut f = json!({"name":"generate","accelerator":false,"request":{"extra":17},"models":[{"class":"Klein","needs":"false"}]});
        if a {
            f["fields"] = fields.clone();
            f["models"][0]["slot"] = json!("aux");
        }
        if b {
            f["request"]["fields"] = fields.clone();
            f["models"][0]["path"] = json!("generate.models.aux");
        }
        let doc = manifest(f);
        let original = doc.clone();
        PackageManifest::validate_for_publish(&doc).unwrap();
        let expected = json!({"fields": fields, "extra":17, "accelerator":false});
        assert_eq!(interface::request(&doc, "generate"), expected);
        let parsed = Interface::parse(&doc).unwrap();
        let c = &parsed.callables[0];
        assert_eq!(c.request.fields[0].name, "strength");
        assert_eq!(c.models[0].path, "generate.models.aux");
        assert_eq!(c.models[0].param, "aux");
        assert!(c.models[0].default.is_none());
        let view = interface::normalized_function(&doc["functions"][0]).unwrap();
        assert_eq!(
            view["models"][0],
            json!({"slot":"aux","path":"generate.models.aux","needs":"false","class":"Klein"})
        );
        assert_eq!(doc, original);
    }
}

#[test]
fn contradictory_fields_and_slots_are_invalid() {
    let fields = json!([{"name":"strength","type":"float"}]);
    for f in [
        json!({"name":"generate","fields":fields,"request":{"fields":[{"name":"strength","type":"int"}]}}),
        json!({"name":"generate","fields":[],"request":{"fields":fields}}),
        json!({"name":"generate","models":[{"slot":"aux","path":"generate.models.other","class":"Klein"}]}),
        json!({"name":"generate","models":[{"slot":"aux","path":"other.models.aux","class":"Klein"}]}),
        json!({"name":"generate","models":[{"path":"generate.models.other.models.aux"}]}),
        json!({"name":"generate","calls":[{"function":"child","package":"demo","models":[{"slot":"aux","path":"child.models.other"}]}]}),
        json!({"name":"generate","models":[{"slot":"aux"},{"path":"generate.models.aux"}]}),
        json!({"name":"generate","request":{"fields":"unexpected"}}),
        json!({"name":"generate","fields":[{"name":"x"},{"name":"x"}]}),
    ] {
        let doc = manifest(f);
        let package: PackageManifest = serde_json::from_value(doc.clone()).unwrap();
        assert!(package.validate_static().is_err(), "{doc}");
        assert!(
            PackageManifest::validate_for_publish(&doc).is_err(),
            "{doc}"
        );
        let parsed = Interface::parse(&doc).unwrap();
        assert!(parsed.callables.is_empty(), "{doc}");
        assert!(parsed.unavailable.iter().any(|(name, _)| name == "generate"), "{doc}");
    }
}

#[test]
fn a_contradictory_function_is_unavailable_alone() {
    let mut doc = manifest(json!({"name":"good","request":{"fields":[{"name":"x","type":"str"}]}}));
    doc["functions"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"bad","models":[{"class":"X"}]}));
    let parsed = Interface::parse(&doc).unwrap();
    let names: Vec<&str> = parsed.callables.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["good"]);
    assert_eq!(parsed.unavailable.len(), 1);
    assert_eq!(parsed.unavailable[0].0, "bad");
}

#[test]
fn legacy_names_and_extensions_survive_a_canonical_read() {
    let mut doc = json!({"schema":"cozy.package.interface/1","entrypoints":[{
        "name":"parent","extension":true, "request":null, "fields":[{"name":"x","type":"str"}],
        "calls":[{"package":"org/app","function":"child","models":[{"param":"aux","extension":42}]}]
    }]});
    let typed = Interface::parse(&doc).unwrap();
    assert_eq!(
        typed.callables[0].calls[0].models[0].path,
        "child.models.aux"
    );
    interface::normalize_functions(&mut doc).unwrap();
    assert_eq!(doc["entrypoints"][0]["extension"], true);
    assert_eq!(
        doc["entrypoints"][0]["calls"][0]["models"][0]["extension"],
        42
    );
    let once = doc.clone();
    interface::normalize_functions(&mut doc).unwrap();
    assert_eq!(doc, once);
}

#[test]
fn retired_fields_apply_to_both_spellings() {
    let f = json!([{"name":"obsolete","type":"str"}]);
    for function in [
        json!({"name":"gen","fields":f}),
        json!({"name":"gen","request":{"fields":f}}),
    ] {
        let mut doc = manifest(function);
        doc["retired_fields"] = json!({"obsolete":"removed"});
        assert!(
            PackageManifest::validate_for_publish(&doc)
                .unwrap_err()
                .iter()
                .any(|why| why.contains("obsolete"))
        );
    }
}
