//! Package fit is the intersection of required bindings for each declared operation.
use std::collections::BTreeMap;

use cozytensors::format::{
    Body, Component, Contract, Dtype, FitBinding, FitResult, FitSource, Header, Location,
    ObjectRef, Tensor, fit_operations,
};

fn contract(name: &str) -> Contract {
    Contract::from_json(
        format!(
            r#"{{
            "format":"cozy.weights/1","component":"{name}","variant":"fixture",
            "encodings":{{"linear":["F32"]}},
            "tensors":[
                ["a.weight",[2,2],"linear",{{"used_by":["edit"]}}],
                ["b.weight",[2,2],"linear",{{"used_by":["generate"]}}]
            ]
        }}"#
        )
        .as_bytes(),
    )
    .unwrap()
}

fn component(name: &str, keys: &[&str]) -> Component {
    Component {
        name: name.into(),
        tensors: keys
            .iter()
            .map(|key| Tensor {
                key: (*key).into(),
                shape: vec![2, 2],
                dtype: Dtype::F32,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 16,
                }),
            })
            .collect(),
        ..Default::default()
    }
}

fn header(components: Vec<Component>) -> Header {
    let header = Header::new(
        vec![ObjectRef::of(&[0; 16])],
        None,
        components,
        Default::default(),
    )
    .unwrap();
    Header::from_cbor(&header.to_cbor().unwrap()).unwrap()
}

#[test]
fn partial_components_without_a_common_operation_have_no_package_fit() {
    let net = contract("net");
    let encoder = contract("encoder");
    let h = header(vec![
        component("encoder", &["b.weight"]),
        component("net", &["a.weight"]),
    ]);
    let fit = fit_operations(
        &["edit", "generate"],
        &[
            FitBinding {
                slot: "model",
                source: FitSource::Base(&net),
                used_by: &[],
            },
            FitBinding {
                slot: "model",
                source: FitSource::Base(&encoder),
                used_by: &[],
            },
        ],
        &BTreeMap::from([("model", &h)]),
    )
    .unwrap();
    assert_eq!(fit.bindings.len(), 2);
    for report in fit.bindings.values() {
        assert_eq!(report.as_ref().unwrap().result, FitResult::Partial);
    }
    assert!(fit.available.is_empty());
}

#[test]
fn missing_bindings_block_only_the_operations_that_require_them() {
    let net = contract("net");
    let h = header(vec![component("net", &["a.weight", "b.weight"])]);
    let input = header(vec![component("unrelated", &["a.weight", "b.weight"])]);
    let bindings = [
        FitBinding {
            slot: "primary",
            source: FitSource::Base(&net),
            used_by: &["edit", "generate"],
        },
        FitBinding {
            slot: "reference",
            source: FitSource::Base(&net),
            used_by: &["edit"],
        },
    ];
    for headers in [
        BTreeMap::from([("primary", &h)]),
        BTreeMap::from([("primary", &h), ("reference", &input)]),
    ] {
        let fit = fit_operations(&["edit", "generate", "workflow"], &bindings, &headers).unwrap();
        assert!(fit.bindings[&("reference", "net")].is_none());
        assert_eq!(fit.available.into_iter().collect::<Vec<_>>(), ["generate"]);
    }
    let headers = BTreeMap::from([("primary", &h), ("reference", &h)]);
    let fit = fit_operations(&["edit", "generate", "workflow"], &bindings, &headers).unwrap();
    assert_eq!(
        fit.available.into_iter().collect::<Vec<_>>(),
        ["edit", "generate"]
    );
    // No weight requirements means no evidence that a checkpoint fits this operation.
    assert!(
        fit_operations(&["workflow"], &[], &headers)
            .unwrap()
            .available
            .is_empty()
    );
}

#[test]
fn one_concrete_variant_has_no_ambiguous_or_undeclared_bindings() {
    let net = contract("net");
    let h = header(vec![component("net", &["a.weight", "b.weight"])]);
    let headers = BTreeMap::from([("model", &h)]);
    let base = FitBinding {
        slot: "model",
        source: FitSource::Base(&net),
        used_by: &[],
    };
    let ops = ["edit", "generate"];
    let mut other = net.clone();
    other.variant = "other".to_string();
    assert!(
        fit_operations(
            &ops,
            &[
                base,
                FitBinding {
                    source: FitSource::Base(&other),
                    ..base
                }
            ],
            &headers
        )
        .is_err()
    );
    assert!(
        fit_operations(
            &ops,
            &[FitBinding {
                used_by: &["eidt"],
                ..base
            }],
            &headers
        )
        .is_err()
    );
    assert!(fit_operations(&ops, &[FitBinding { slot: "", ..base }], &headers).is_err());
    assert!(fit_operations(&["edit", "edit"], &[base], &headers).is_err());
    assert!(fit_operations(&[""], &[base], &headers).is_err());
    let mut open = net.clone();
    open.config.insert("dim".into(), 2.into());
    open.open.push("dim".into());
    // Until Load regenerates an open contract there is no concrete choice to match.
    assert!(
        fit_operations(
            &ops,
            &[FitBinding {
                source: FitSource::Base(&open),
                ..base
            }],
            &headers
        )
        .is_err()
    );
}
