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
        artifacts: ArtifactResolver::None,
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
        artifacts: ArtifactResolver::None,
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

#[tokio::test]
async fn bind_resolves_artifact_digest_and_run_output_handles_without_local_file() {
    let callable: Callable = serde_json::from_value(json!({
        "name": "remove_background",
        "accelerator": true,
        "request": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
    }))
    .unwrap();
    let interface = Interface { callables: vec![callable], ..Default::default() };
    let dir = tempfile::tempdir().unwrap();
    let digest = api::ids::Digest::of(b"remote-png-bytes");
    let resolved = crate::artifacts::ResolvedArtifact {
        digest,
        length: 2048,
        media_type: "image/png".into(),
        project_id: Some("proj-alpha".into()),
        machine: Some("pod-gpu-1".into()),
        run_id: Some(api::ids::RunId::try_from("run-abc123".to_owned()).unwrap()),
        sent_id: Some(crate::store::Sent::for_test("run-abc123")),
        output: Some(("image".into(), 0)),
        lease_id: Some("lease-xyz".into()),
        local_path: None,
    };

    // 1. Bind via `artifact:sha256:<hex>` in `--file`.
    let terms_digest = Terms {
        input: None,
        inputs: vec![],
        input_text: None,
        assets: vec![FileTerm {
            name: Some("image".into()),
            file: api::ids::artifact_handle(&digest),
        }],
        fidelities: vec![],
        loras: vec![],
        key: "chain-digest".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None,
        artifacts: ArtifactResolver::Mock(vec![resolved.clone()]),
    };
    let bound_digest = bind(
        "_/birefnet/remove_background",
        None,
        "",
        &interface,
        &interface.callables[0],
        &terms_digest,
    )
    .await
    .unwrap();
    assert_eq!(bound_digest.payload["image"], json!(digest.to_string()));
    assert_eq!(bound_digest.files.len(), 1);
    assert_eq!(
        bound_digest.files[0].remote.as_ref().and_then(|r| r.machine.as_deref()),
        Some("pod-gpu-1")
    );

    // 2. Bind via `run:<id>/<output>` in `key=value` term.
    let terms_run = Terms {
        input: None,
        inputs: vec!["image=run:run-abc123/image".into()],
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key: "chain-run".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None,
        artifacts: ArtifactResolver::Mock(vec![resolved.clone()]),
    };
    let bound_run = bind(
        "_/birefnet/remove_background",
        None,
        "",
        &interface,
        &interface.callables[0],
        &terms_run,
    )
    .await
    .unwrap();
    assert_eq!(bound_run.payload["image"], json!(digest.to_string()));
    assert_eq!(bound_run.files[0].digest, digest);
    assert_eq!(
        bound_run.files[0].remote.as_ref().and_then(|r| r.lease_id.as_deref()),
        Some("lease-xyz")
    );

    // 3. Bind positional `artifact:sha256:<hex>` directly to the free media input.
    let terms_positional = Terms {
        input: None,
        inputs: vec![api::ids::artifact_handle(&digest)],
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key: "chain-positional".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None,
        artifacts: ArtifactResolver::Mock(vec![resolved]),
    };
    let bound_positional = bind(
        "_/birefnet/remove_background",
        None,
        "",
        &interface,
        &interface.callables[0],
        &terms_positional,
    )
    .await
    .unwrap();
    assert_eq!(bound_positional.payload["image"], json!(digest.to_string()));
    assert_eq!(bound_positional.files.len(), 1);
    assert_eq!(bound_positional.files[0].digest, digest);
    assert_eq!(
        bound_positional.files[0].remote.as_ref().and_then(|r| r.machine.as_deref()),
        Some("pod-gpu-1")
    );

    // 4. Unknown artifact ref fails loudly with `artifact_not_found`.
    let terms_missing = Terms {
        input: None,
        inputs: vec!["image=run:run-missing/image".into()],
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key: "chain-missing".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None,
        artifacts: ArtifactResolver::Mock(vec![]),
    };
    let err = bind(
        "_/birefnet/remove_background",
        None,
        "",
        &interface,
        &interface.callables[0],
        &terms_missing,
    )
    .await
    .unwrap_err();
    assert_eq!(err.code, "artifact_not_found");
}

#[test]
fn sdxl_validate_refuses_array_and_object_edit_roles_while_allowing_references() {
    let sdxl_builtin = api::builtins::find("sdxl").expect("sdxl builtin");
    let sdxl_interface = sdxl_builtin.interface();
    let sdxl_callable = sdxl_interface
        .callables
        .iter()
        .find(|c| c.name == "image")
        .expect("sdxl/image callable");
    let file_digest = format!("sha256:{}", "a".repeat(64));

    // 1. Array-form `references` with `role: "edit"` inside prompt object is refused.
    let mut array_edit_doc: Map<String, Value> = serde_json::from_value(json!({
        "instructions": {
            "text": "Change <hero>'s jacket to crimson",
            "references": [
                {"key": "hero", "type": "image", "file": file_digest, "role": "edit"}
            ]
        }
    }))
    .unwrap();
    let err_arr = validate("_/sdxl/image", None, sdxl_callable, &mut array_edit_doc).unwrap_err();
    assert_eq!(err_arr.kind, Kind::Validation);
    assert_eq!(err_arr.code, "edit_unsupported");

    // 2. Object-form `references` with `role: "edit"` inside prompt object is refused.
    let mut obj_edit_doc: Map<String, Value> = serde_json::from_value(json!({
        "instructions": {
            "text": "Change <hero>'s jacket to crimson",
            "references": {
                "hero": {"type": "image", "file": file_digest, "role": "edit"}
            }
        }
    }))
    .unwrap();
    let err_obj = validate("sdxl/image", None, sdxl_callable, &mut obj_edit_doc).unwrap_err();
    assert_eq!(err_obj.kind, Kind::Validation);
    assert_eq!(err_obj.code, "edit_unsupported");

    // 3. Top-level object-form `references` with `role: "edit"` is also refused.
    let mut top_obj_edit_doc: Map<String, Value> = serde_json::from_value(json!({
        "instructions": "Change jacket to crimson",
        "references": {
            "hero": {"type": "image", "file": file_digest, "role": "edit"}
        }
    }))
    .unwrap();
    let err_top = validate("_/sdxl/image", None, sdxl_callable, &mut top_obj_edit_doc).unwrap_err();
    assert_eq!(err_top.kind, Kind::Validation);
    assert_eq!(err_top.code, "edit_unsupported");

    // 4. Plain `role: "reference"` (both array-form and object-form) continues to pass.
    let mut array_ref_doc: Map<String, Value> = serde_json::from_value(json!({
        "instructions": {
            "text": "Portrait styled like <hero>",
            "references": [
                {"key": "hero", "type": "image", "file": file_digest, "role": "reference"}
            ]
        }
    }))
    .unwrap();
    validate("_/sdxl/image", None, sdxl_callable, &mut array_ref_doc)
        .expect("array-form role=reference must pass on SDXL");

    let mut obj_ref_doc: Map<String, Value> = serde_json::from_value(json!({
        "instructions": {
            "text": "Portrait styled like <hero>",
            "references": {
                "hero": {"type": "image", "file": file_digest, "role": "reference"}
            }
        }
    }))
    .unwrap();
    validate("_/sdxl/image", None, sdxl_callable, &mut obj_ref_doc)
        .expect("object-form role=reference must pass on SDXL");
}
