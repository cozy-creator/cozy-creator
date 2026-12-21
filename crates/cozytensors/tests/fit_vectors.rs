//! The weight-contract and fit conformance vectors (`crates/tensorfs/spec/vectors/fit.json`).
//! TensorHub's Go port runs the same file; both must produce these digests and reports.

use std::collections::BTreeMap;

use cozytensors::format::{Body, Component, Config, Contract, Dtype, Encoding, Header, Location, ObjectRef, Part, Tensor};
use serde::Deserialize;
use serde_json::Value;

const VECTORS: &str = include_str!("../../tensorfs/spec/vectors/fit.json");

#[derive(Deserialize)]
struct Vectors { format: String, contracts: BTreeMap<String, Named>, cases: Vec<Case>, invalid: Vec<Invalid> }

#[derive(Deserialize)]
struct Named { digest: String, contract: Value }

#[derive(Deserialize)]
struct Case { name: String, contract: String, kind: String, component: Stored, expected: Value }

/// A stored component: each tensor `[key, dtype, shape]`, or `[key, dtype, shape, {scheme, params, parts}]` when encoded.
#[derive(Deserialize)]
struct Stored {
    name: String,
    #[serde(default)]
    config: Config,
    #[serde(default)]
    assets: Vec<String>,
    #[serde(default)]
    tensors: Vec<Vec<Value>>,
}

#[derive(Deserialize)]
struct Invalid { name: String, contract: Value }

fn vectors() -> Vectors {
    let v: Vectors = serde_json::from_str(VECTORS).expect("fit.json parses");
    assert_eq!(v.format, "cozy.fit-vectors/1");
    v
}

fn contract(value: &Value) -> cozytensors::format::Result<Contract> {
    Contract::from_json(&serde_json::to_vec(value).expect("a JSON value"))
}

/// Every tensor at offset 0 of one chunk long enough for the largest: a real `Header` reads it.
fn component(s: &Stored) -> Component {
    let tensors = s.tensors.iter().map(|row| {
        let text = |i: usize| row[i].as_str().expect("a key, dtype or scheme").to_owned();
        let shape: Vec<u64> = serde_json::from_value(row[2].clone()).expect("a shape");
        let dtype = Dtype::parse(&text(1));
        let length = dtype.byte_len(&shape).expect("a known dtype");
        let body = match row.len() {
            3 => Body::Data(Location { chunk: 0, offset: 0, length }),
            _ => {
                let schema = &row[3];
                let encoding = Encoding {
                    scheme: schema["scheme"].as_str().unwrap().into(),
                    params: serde_json::from_value(schema["params"].clone()).unwrap(),
                };
                let parts = schema["parts"].as_array().unwrap().iter().map(|p| {
                    let dtype = Dtype::parse(p[1].as_str().unwrap());
                    let shape: Vec<u64> = serde_json::from_value(p[2].clone()).unwrap();
                    let length = dtype.byte_len(&shape).unwrap();
                    Part { role: p[0].as_str().unwrap().into(), dtype, shape, chunk: 0, offset: 0, length }
                }).collect();
                Body::Encoded { encoding, parts }
            }
        };
        Tensor { key: text(0), dtype, shape, body }
    });
    Component {
        name: s.name.clone(),
        config: s.config.clone(),
        tensors: tensors.collect(),
        assets: s.assets.iter().map(|a| (a.clone(), ObjectRef::of(a.as_bytes()))).collect(),
        ..Default::default()
    }
}

#[test]
fn contracts_parse_round_trip_and_have_their_digests() {
    for (name, named) in vectors().contracts {
        let c = contract(&named.contract).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(c.digest().unwrap(), named.digest, "{name}: canonical JSON {}", String::from_utf8_lossy(&c.canonical_json().unwrap()));
        assert_eq!(serde_json::to_value(&c).unwrap(), named.contract, "{name}: writes back what it read");
    }
}

#[test]
fn invalid_contracts_are_refused() {
    for case in vectors().invalid {
        assert!(contract(&case.contract).is_err(), "{} was accepted", case.name);
    }
}

#[test]
fn fit_reports_match() {
    let v = vectors();
    for case in &v.cases {
        let c = contract(&v.contracts[&case.contract].contract).unwrap();
        let stored = component(&case.component);
        let fit = match case.kind.as_str() {
            "base" => c.fit(&stored),
            "adapter" => c.fit_adapter(&stored),
            other => panic!("{}: kind {other}", case.name),
        };
        assert_eq!(serde_json::to_value(fit.unwrap()).unwrap(), case.expected, "{}", case.name);
    }
}

/// Fit reads a component parsed from real header bytes the same as one built in memory.
#[test]
fn fit_reads_a_header_through_cbor() {
    let v = vectors();
    let case = v.cases.iter().find(|c| c.name.contains("through CBOR")).expect("the CBOR case");
    let stored = component(&case.component);
    let longest = stored.tensors.iter().flat_map(Tensor::locations).map(|(_, l)| l.length).max().unwrap_or(1);
    let chunk = ObjectRef::new("0".repeat(64), longest).unwrap();
    let header = Header::new(vec![chunk], None, vec![stored], Default::default()).unwrap();
    let read = Header::from_cbor(&header.to_cbor().unwrap()).unwrap();
    let c = contract(&v.contracts[&case.contract].contract).unwrap();
    let fit = c.fit(read.component(&case.component.name).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(fit).unwrap(), case.expected);
}

#[test]
fn every_encoded_vector_round_trips_through_the_header() {
    let v = vectors();
    for case in v.cases.iter().filter(|case| case.component.tensors.iter().any(|t| t.len() > 3)) {
        let c = contract(&v.contracts[&case.contract].contract).unwrap();
        let stored = component(&case.component);
        let longest = stored.tensors.iter().flat_map(Tensor::locations).map(|(_, l)| l.length).max().unwrap();
        let chunk = ObjectRef::new("0".repeat(64), longest).unwrap();
        let header = Header::new(vec![chunk], None, vec![stored], Default::default()).unwrap();
        let read = Header::from_cbor(&header.to_cbor().unwrap()).unwrap();
        let fit = c.fit(read.component(&case.component.name).unwrap()).unwrap();
        assert_eq!(serde_json::to_value(fit).unwrap(), case.expected, "{}", case.name);
    }
}

#[test]
fn rank_and_scalar_controls_are_independent_of_encoded_weights() {
    let v = vectors();
    let mut checked = 0;
    for case in &v.cases {
        if case.kind != "adapter" { continue; }
        let c = contract(&v.contracts[&case.contract].contract).unwrap();
        let report = c.fit_adapter(&component(&case.component)).unwrap();
        assert_eq!(serde_json::to_value(report).unwrap(), case.expected, "{}", case.name);
        checked += 1;
    }
    assert!(checked >= 5);
}

#[test]
fn partial_fit_is_never_a_blanket_authorization() {
    let c = Contract::from_json(br#"{
        "format":"cozy.weights/1","component":"transformer","variant":"optional",
        "encodings":{"dense":["F32"]},
        "tensors":[["a",[1],"dense",{"used_by":["edit"]}],["b",[1],"dense",{"used_by":["generate"]}]]
    }"#).unwrap();
    let stored = |key: &str| component(&Stored {
        name: "transformer".into(), config: Config::new(), assets: vec![],
        tensors: vec![vec![Value::from(key), Value::from("F32"), serde_json::json!([1])]],
    });
    let a = c.fit(&stored("a")).unwrap();
    let b = c.fit(&stored("b")).unwrap();
    assert!(a.permits("edit") && !a.permits("generate"));
    assert!(b.permits("generate") && !b.permits("edit"));
    let missing = c.fit(&Component::default()).unwrap();
    assert!(!missing.permits("edit") && !missing.permits("generate"));
    assert!(!["edit", "generate"].iter().any(|name| [&a, &b].iter().all(|f| f.permits(name))));
}

#[test]
fn saved_tensor_cannot_hide_a_missing_factor() {
    let c = Contract::from_json(br#"{
        "format":"cozy.weights/1","component":"transformer","variant":"test",
        "encodings":{"dense":["BF16"]},"tensors":[["q",[1],"dense"],["q.weight",[2,2],"dense"]]
    }"#).unwrap();
    let mut adapter = component(&Stored {
        name: "transformer".into(), config: Config::new(), assets: vec![],
        tensors: vec![
            serde_json::from_str(r#"["q.lora_A.weight","BF16",[1,2]]"#).unwrap(),
            serde_json::from_str(r#"["q","BF16",[1]]"#).unwrap(),
        ],
    });
    for _ in 0..2 {
        let fit = c.fit_adapter(&adapter).unwrap();
        assert_eq!(fit.problems.len(), 1);
        assert_eq!(fit.problems[0].reason, cozytensors::format::Reason::Unpaired);
        assert_eq!(fit.checked, 2);
        adapter.tensors.reverse();
    }
}
