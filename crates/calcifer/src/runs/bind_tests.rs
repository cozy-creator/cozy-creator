use super::*;
use serde_json::json;

async fn shape_term(raw: &str, nullable: bool) -> Result<Bound, Error> {
    let shape = json!({"input": "aspect_ratio"});
    let ty = if nullable { json!({"union": ["null", shape]}) } else { shape };
    let callable: Callable = serde_json::from_value(json!({
        "name": "canvas", "accelerator": false,
        "request": {"fields": [{"name": "aspect_ratio", "type": ty}]}
    })).unwrap();
    let interface = Interface { callables: vec![callable], ..Default::default() };
    let dir = tempfile::tempdir().unwrap();
    let terms = Terms {
        input: None,
        inputs: vec![format!("aspect_ratio={raw}")],
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key: "shape-scalar".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None,
    };
    bind("fixture/canvas", None, "", &interface, &interface.callables[0], &terms).await
}

#[tokio::test]
async fn xs159_nullable_shape_keeps_the_direct_shapes_scalar_spelling() {
    // The six valid ratio spellings must bind equally for direct and optional shapes.
    for raw in ["16:1", "1:16", "32000:2000", "17:1", "1:17", "32768:32"] {
        let direct = shape_term(raw, false).await.unwrap();
        let nullable = shape_term(raw, true).await.unwrap();
        assert_eq!(nullable.payload, direct.payload, "{raw}");
        assert_eq!(nullable.payload["aspect_ratio"], raw);
        assert!(nullable.ignored.is_empty() && nullable.notes.is_empty());
    }
    // Optionality still accepts null and does not make an empty shape valid.
    assert_eq!(shape_term("null", true).await.unwrap().payload["aspect_ratio"], Value::Null);
    // 0.23 validates ratio syntax before Runtime for both direct and optional fields.
    for raw in ["", "unrecognized-ratio"] {
        let direct = shape_term(raw, false).await.unwrap_err();
        let nullable = shape_term(raw, true).await.unwrap_err();
        assert_eq!(nullable.code, direct.code, "{raw}");
        assert_eq!(nullable.kind, direct.kind, "{raw}");
    }
}

#[test]
fn xs159_shape_union_keeps_json_primitives_and_text_precedence() {
    let ty = Type::Union { branches: vec![Type::Shape, Type::Null, Type::Bool, Type::Int], tag_field: None };
    assert_eq!(scalar(&ty, "None"), Some(json!("None")));
    assert_eq!(scalar(&ty, "null"), Some(Value::Null));
    assert_eq!(scalar(&ty, "true"), Some(json!(true)));
    assert_eq!(scalar(&ty, "True"), Some(json!("True")));
    assert_eq!(scalar(&ty, "20.0"), Some(json!(20)));
}

#[tokio::test]
async fn cozy_run_passes_through_and_validates_edit_frame_and_face_identity() {
    let callable: Callable = serde_json::from_value(json!({
        "name": "image",
        "accelerator": false,
        "request": {"fields": [{"name": "prompt", "type": "str"}]}
    }))
    .unwrap();
    let interface = Interface { callables: vec![callable], ..Default::default() };
    let dir = tempfile::tempdir().unwrap();
    let mk_terms = |inputs: Vec<String>| Terms {
        input: None,
        inputs,
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key: "universal-fields".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None,
    };

    // Valid edit_frame + face_identity pass through without being stripped or warned as ignored.
    let ok = bind(
        "_/qwen-image-2/image",
        None,
        "",
        &interface,
        &interface.callables[0],
        &mk_terms(vec![
            "prompt=extend sky".into(),
            r#"edit_frame:={"x":-0.5,"y":0,"w":2,"h":1}"#.into(),
            "face_identity=Refine".into(),
        ]),
    )
    .await
    .unwrap();
    assert!(ok.ignored.is_empty(), "universal fields must not be ignored: {:?}", ok.ignored);
    assert_eq!(ok.payload["edit_frame"], json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}));
    assert_eq!(ok.payload["face_identity"], json!("refine"));

    // Non-overlapping edit_frame and invalid face_identity fail loudly instead of silently dropping.
    let bad_frame = bind(
        "_/qwen-image-2/image",
        None,
        "",
        &interface,
        &interface.callables[0],
        &mk_terms(vec![
            "prompt=extend sky".into(),
            r#"edit_frame:={"x":1.5,"y":0,"w":1,"h":1}"#.into(),
        ]),
    )
    .await
    .unwrap_err();
    assert_eq!(bad_frame.code, "request_payload_invalid");

    let bad_face = bind(
        "_/qwen-image-2/image",
        None,
        "",
        &interface,
        &interface.callables[0],
        &mk_terms(vec![
            "prompt=portrait".into(),
            "face_identity=turbo".into(),
        ]),
    )
    .await
    .unwrap_err();
    assert_eq!(bad_face.code, "request_payload_invalid");
}
