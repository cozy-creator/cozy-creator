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

#[tokio::test]
async fn a_schema_reaches_the_model_in_its_own_order() {
    let callable: Callable = serde_json::from_value(json!({"name": "ask", "accelerator": false,
        "request": {"fields": [{"name": "schema", "type": {"map": {"key": "str", "value": "json"}}}, {"name": "prompt", "type": "str"}]}})).unwrap();
    let interface = Interface { callables: vec![callable], ..Default::default() };
    let dir = tempfile::tempdir().unwrap();
    let schema = r#"{"type":"object","properties":{"why":{"type":"string"},"answer":{"type":"integer"}}}"#;
    let terms = Terms {
        input: None,
        inputs: vec![format!("schema:={schema}"), "prompt=Hi".into()],
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key: "own-order".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None,
        artifacts: ArtifactResolver::None,
    };
    let bound = bind("fixture/ask", None, "", &interface, &interface.callables[0], &terms).await.unwrap();
    assert_eq!(bound.json().get(), format!(r#"{{"prompt":"Hi","schema":{schema}}}"#));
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
async fn cozy_run_passes_through_and_validates_edit_frame_and_refuses_retired_face_identity() {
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

    // Valid edit_frame passes through without being stripped or warned as ignored.
    let ok = bind(
        "_/qwen-image-2/image",
        None,
        "",
        &interface,
        &interface.callables[0],
        &mk_terms(vec![
            "prompt=extend sky".into(),
            r#"edit_frame:={"x":-0.5,"y":0,"w":2,"h":1}"#.into(),
        ]),
    )
    .await
    .unwrap();
    assert!(ok.ignored.is_empty(), "universal fields must not be ignored: {:?}", ok.ignored);
    assert_eq!(ok.payload["edit_frame"], json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}));

    // Non-overlapping edit_frame fails loudly instead of silently dropping.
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

    // Retired universal `face_identity` option fails loudly with `option_retired`.
    let retired_face = bind(
        "_/qwen-image-2/image",
        None,
        "",
        &interface,
        &interface.callables[0],
        &mk_terms(vec![
            "prompt=portrait".into(),
            "face_identity=refine".into(),
        ]),
    )
    .await
    .unwrap_err();
    assert_eq!(retired_face.code, "option_retired");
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
    let sdxl_interface = Interface::parse(&json!({
        "format": "cozy.package/1",
        "package": "_/sdxl",
        "release": "0.1.0",
        "functions": [{
            "name": "image",
            "supports_edit": false,
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": {"kinds": ["image"], "labels": [{"as": "{description}"}]}}},
                    {"name": "references", "type": "json", "wire": "optional"}
                ]
            },
            "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
        }]
    }))
    .expect("synthetic sdxl interface");
    let sdxl_callable = &sdxl_interface.callables[0];
    let file_digest = format!("sha256:{}", "a".repeat(64));

    // 1. Array-form `references` with `role: "edit"` inside prompt object is refused.
    let mut array_edit_doc: Map<String, Value> = serde_json::from_value(json!({
        "prompt": {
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
        "prompt": {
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
        "prompt": "Change jacket to crimson",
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
        "prompt": {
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
        "prompt": {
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

#[tokio::test]
async fn cl1421_inline_prompt_references_bind_attached_files_and_refuse_unstaged_at_submit() {
    let builtin = api::builtins::find("minimax-h3-image").expect("minimax-h3-image builtin");
    let interface = builtin.interface();
    let callable = interface
        .callables
        .iter()
        .find(|c| c.name == "generate")
        .expect("minimax-h3-image/generate callable");

    let dir = tempfile::tempdir().unwrap();
    let digest = api::ids::Digest::of(b"fake-webp-bytes");
    let handle = api::ids::artifact_handle(&digest);
    let resolved = crate::artifacts::ResolvedArtifact {
        digest,
        length: 512,
        media_type: "image/webp".into(),
        project_id: None,
        machine: Some("pod-a".into()),
        run_id: None,
        sent_id: None,
        output: None,
        lease_id: None,
        local_path: None,
    };
    let mk_terms = |inputs: Vec<String>, assets: Vec<FileTerm>| Terms {
        input: None,
        inputs,
        input_text: None,
        assets,
        fidelities: vec![],
        loras: vec![],
        key: "cl1421".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips {
            dir: dir.path().join("clips"),
            home: platform::paths::Home::under(dir.path()),
        },
        project: None,
        artifacts: ArtifactResolver::Mock(vec![resolved.clone()]),
    };

    // 1. Named `--file a1=<handle>` bound by `"file":"a1"` inside inline `prompt:=...`.
    let bound_named = bind(
        "_/minimax-h3-image/generate",
        None,
        "",
        &interface,
        callable,
        &mk_terms(
            vec![r#"prompt:={"text":"make <a1> realistic","references":[{"key":"a1","type":"image","file":"a1","role":"edit"}]}"#.into()],
            vec![FileTerm { name: Some("a1".into()), file: handle.clone() }],
        ),
    )
    .await
    .unwrap();
    assert_eq!(bound_named.payload["prompt"]["references"][0]["file"], json!(digest.to_string()));
    assert_eq!(bound_named.files.len(), 1);
    assert_eq!(bound_named.files[0].field, "prompt.references.0.file");
    assert!(bound_named.notes.is_empty(), "unexpected notes: {:?}", bound_named.notes);

    // 2. Dotted `--file prompt.references.0.file=<handle>` merges into inline JSON without wiping sibling keys.
    let bound_dotted = bind(
        "_/minimax-h3-image/generate",
        None,
        "",
        &interface,
        callable,
        &mk_terms(
            vec![r#"prompt:={"text":"make <a1> realistic","references":[{"key":"a1","type":"image","role":"edit"}]}"#.into()],
            vec![FileTerm {
                name: Some("prompt.references.0.file".into()),
                file: handle.clone(),
            }],
        ),
    )
    .await
    .unwrap();
    assert_eq!(bound_dotted.payload["prompt"]["text"], json!("make <a1> realistic"));
    assert_eq!(bound_dotted.payload["prompt"]["references"][0]["key"], json!("a1"));
    assert_eq!(bound_dotted.payload["prompt"]["references"][0]["role"], json!("edit"));
    assert_eq!(bound_dotted.payload["prompt"]["references"][0]["file"], json!(digest.to_string()));
    assert_eq!(bound_dotted.files.len(), 1);

    // 2b. Empty references array and string-shorthand references both bind cleanly.
    let bound_empty = bind(
        "_/minimax-h3-image/generate",
        None,
        "",
        &interface,
        callable,
        &mk_terms(
            vec![r#"prompt:={"text":"a quiet harbor","references":[]}"#.into()],
            vec![],
        ),
    )
    .await
    .unwrap();
    assert!(bound_empty.files.is_empty());

    let bound_shorthand = bind(
        "_/minimax-h3-image/generate",
        None,
        "",
        &interface,
        callable,
        &mk_terms(
            vec![r#"prompt:={"text":"edit <a1>","references":["a1"]}"#.into()],
            vec![FileTerm { name: Some("a1".into()), file: handle }],
        ),
    )
    .await
    .unwrap();
    assert_eq!(bound_shorthand.payload["prompt"]["references"][0], json!(digest.to_string()));
    assert_eq!(bound_shorthand.files.len(), 1);

    // 3. Wrong reference file name fails immediately at submit (before placement).
    let err_wrong = bind(
        "_/minimax-h3-image/generate",
        None,
        "",
        &interface,
        callable,
        &mk_terms(
            vec![r#"prompt:={"text":"make <a1> realistic","references":[{"key":"a1","type":"image","file":"nonexistent","role":"edit"}]}"#.into()],
            vec![],
        ),
    )
    .await
    .unwrap_err();
    assert_eq!(err_wrong.code, "input_file_absent");
    assert!(err_wrong.message.contains("prompt.references.0.file"));

    // 4. Missing `file` or disallowed raw `path` locator on a non-text prompt reference fails immediately with `input_not_staged`.
    let err_missing = bind(
        "_/minimax-h3-image/generate",
        None,
        "",
        &interface,
        callable,
        &mk_terms(
            vec![r#"prompt:={"text":"make <a1> realistic","references":[{"key":"a1","type":"image","role":"edit"}]}"#.into()],
            vec![],
        ),
    )
    .await
    .unwrap_err();
    assert_eq!(err_missing.code, "input_not_staged");
    assert!(err_missing.message.contains("prompt.references.0.file"));

    let err_disallowed = bind(
        "_/minimax-h3-image/generate",
        None,
        "",
        &interface,
        callable,
        &mk_terms(
            vec![r#"prompt:={"text":"make <a1> realistic","references":[{"key":"a1","type":"image","path":"/etc/passwd","role":"edit"}]}"#.into()],
            vec![],
        ),
    )
    .await
    .unwrap_err();
    assert_eq!(err_disallowed.code, "input_not_staged");
    assert!(err_disallowed.message.contains("prompt.references.0.path"));

    // 5. Text-only `Type::Str` prompts (cl-944) are never falsely rejected by `validate_staged_files`.
    let str_iface = Interface::parse(&json!({
        "format": "cozy.package/1",
        "package": "acme/text-prompt",
        "release": "0.1.0",
        "functions": [{
            "name": "image",
            "request": {"fields": [{"name": "prompt", "type": "str"}]},
            "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
        }]
    }))
    .unwrap();
    let str_callable = &str_iface.callables[0];
    let bound_str = bind(
        "acme/text-prompt/image",
        None,
        "",
        &str_iface,
        str_callable,
        &mk_terms(
            vec![r#"prompt:={"text":"a cat in snow","references":[{"key":"a1","type":"image","file":"ignored.png"}]}"#.into()],
            vec![],
        ),
    )
    .await
    .unwrap();
    assert!(bound_str.files.is_empty());

    // 6. Orbit can use exactly one picture. Refuse a pair before it can lose its second sheet.
    let orbit_iface = api::builtins::find("orbit").expect("orbit builtin").interface();
    let orbit_callable = orbit_iface.callables.iter().find(|c| c.name == "orbit").unwrap();
    let picture = |key: &str| json!({"key": key, "type": "image", "file": digest.to_string()});
    let mut single = Map::from_iter([("prompt".into(), json!({
        "text": "Turn around <person>", "references": [picture("person")]
    }))]);
    validate("_/orbit/orbit", None, orbit_callable, &mut single).unwrap();
    let mut pair = Map::from_iter([("prompt".into(), json!({
        "text": "Turn around <person>", "references": [picture("face"), picture("body")]
    }))]);
    let err = validate("_/orbit/orbit", None, orbit_callable, &mut pair).unwrap_err();
    assert_eq!(err.code, "request_payload_invalid");
    assert!(err.message.contains("at most 1"), "{}", err.message);

    for bad in [
        vec![],
        vec!["prompt=smooth 360 degree turn".into()],
        vec![r#"prompt:={"text":"smooth 360 degree turn","references":[]}"#.into()],
    ] {
        let err = bind("_/orbit/orbit", None, "", &orbit_iface, orbit_callable, &mk_terms(bad, vec![]))
            .await
            .unwrap_err();
        assert_eq!(err.code, "request_payload_invalid");
        assert!(err.message.contains("requires at least 1 image reference"), "{}", err.message);
    }
}

#[tokio::test]
async fn prompt_binds_canonically_and_retired_instructions_and_multibeat_fail_loudly() {
    let dir = tempfile::tempdir().unwrap();
    let make_terms = |inputs: Vec<String>, key: String| Terms {
        input: None,
        inputs,
        input_text: None,
        assets: vec![],
        fidelities: vec![],
        loras: vec![],
        key,
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips {
            dir: dir.path().join("clips"),
            home: platform::paths::Home::under(dir.path()),
        },
        project: None,
        artifacts: ArtifactResolver::None,
    };

    for (pkg, target) in [
        ("minimax-h3-image", "_/minimax-h3-image/generate"),
        ("p-h3-image", "_/p-h3-image/generate"),
        ("minimax-h3", "_/minimax-h3/generate"),
    ] {
        let builtin = api::builtins::find(pkg).expect("builtin exists");
        let interface = builtin.interface();
        let callable = interface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .expect("generate callable");
        let bound = bind(
            target,
            None,
            "",
            &interface,
            callable,
            &make_terms(vec!["prompt=a red fox".into()], format!("prompt-ok-{pkg}")),
        )
        .await
        .unwrap();
        assert_eq!(bound.payload["prompt"], json!("a red fox"), "{target}");
        assert!(bound.ignored.is_empty(), "{target} ignored: {:?}", bound.ignored);

        let retired = bind(
            target,
            None,
            "",
            &interface,
            callable,
            &make_terms(
                vec!["instructions=a red fox".into()],
                format!("retired-instructions-{pkg}"),
            ),
        )
        .await
        .unwrap_err();
        assert_eq!(retired.code, "option_retired", "{target}: {retired:?}");
    }

    let h3 = api::builtins::find("minimax-h3").expect("minimax-h3 builtin");
    let h3_iface = h3.interface();
    let h3_gen = h3_iface
        .callables
        .iter()
        .find(|c| c.name == "generate")
        .expect("minimax-h3/generate");
    for retired_key in ["summary", "beats", "soundscape", "music"] {
        let err = bind(
            "_/minimax-h3/generate",
            None,
            "",
            &h3_iface,
            h3_gen,
            &make_terms(
                vec![format!("{retired_key}=legacy")],
                format!("retired-h3-{retired_key}"),
            ),
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, "option_retired", "minimax-h3/generate must refuse {retired_key}: {err:?}");
    }
}

#[tokio::test]
async fn unbound_file_parameter_and_json_prompt_scalar_fail_loudly() {
    let dir = tempfile::tempdir().unwrap();
    let digest = api::ids::Digest::of(b"portrait-webp");
    let handle = api::ids::artifact_handle(&digest);
    let resolved = crate::artifacts::ResolvedArtifact {
        digest, length: 256, media_type: "image/webp".into(), project_id: None,
        machine: Some("pod-a".into()), run_id: None, sent_id: None, output: None, lease_id: None, local_path: None,
    };
    let mk_terms = |inputs: Vec<String>, assets: Vec<FileTerm>| Terms {
        input: None, inputs, input_text: None, assets, fidelities: vec![], loras: vec![],
        key: "p1-10-bind".into(), paths: BTreeMap::new(), digests: None,
        clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
        project: None, artifacts: ArtifactResolver::Mock(vec![resolved.clone()]),
    };

    // 1. Required file-list callables reject unbound `--file image=...` and missing `references`.
    let list_iface = Interface::parse(&json!({
        "format": "cozy.package/1",
        "package": "acme/multi-ref",
        "release": "0.1.0",
        "functions": [
            {
                "name": "extract",
                "request": {"fields": [{"name": "references", "type": {"list": {"asset": "image"}}}]},
                "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
            },
            {
                "name": "refine",
                "request": {"fields": [
                    {"name": "image", "type": {"asset": "image"}},
                    {"name": "references", "type": {"list": {"asset": "image"}}}
                ]},
                "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
            }
        ]
    }))
    .unwrap();
    let extract_fn = list_iface.callables.iter().find(|c| c.name == "extract").unwrap();
    let refine_fn = list_iface.callables.iter().find(|c| c.name == "refine").unwrap();
    for (uri, callable, assets, code, needle) in [
        ("acme/multi-ref/extract", extract_fn, vec![FileTerm { name: Some("image".into()), file: handle.clone() }], "file_field_unknown", "image"),
        ("acme/multi-ref/extract", extract_fn, vec![], "request_payload_invalid", "references"),
        ("acme/multi-ref/refine", refine_fn, vec![FileTerm { name: Some("image".into()), file: handle.clone() }], "request_payload_invalid", "references"),
    ] {
        let err = bind(uri, None, "", &list_iface, callable, &mk_terms(vec![], assets)).await.unwrap_err();
        assert_eq!(err.code, code, "{uri}: {err:?}");
        assert!(err.message.contains(needle), "{uri}: {err:?}");
    }
    let bound_ref = bind("acme/multi-ref/extract", None, "", &list_iface, extract_fn,
        &mk_terms(vec![], vec![FileTerm { name: Some("references".into()), file: handle.clone() }])).await.unwrap();
    assert_eq!(bound_ref.payload["references"], json!([digest.to_string()]));
    assert_eq!(bound_ref.files.len(), 1);

    // 2. Unbound `--file unknown_param=...` and JSON `prompt=` (missing `:=`) both fail loudly.
    let mm_iface = api::builtins::find("minimax-h3-image").unwrap().interface();
    let mm_fn = mm_iface.callables.iter().find(|c| c.name == "generate").unwrap();
    for (inputs, assets, code, needle) in [
        (vec!["prompt=a fox".into()], vec![FileTerm { name: Some("unknown_param".into()), file: handle }], "file_field_unknown", "unknown_param"),
        (vec![r#"prompt={"text":"edit <a1>","references":[{"key":"a1","type":"image","file":"a1"}]}"#.into()], vec![], "prompt_needs_structured_operator", ":="),
    ] {
        let err = bind("_/minimax-h3-image/generate", None, "", &mm_iface, mm_fn, &mk_terms(inputs, assets)).await.unwrap_err();
        assert_eq!(err.code, code, "{err:?}");
        assert!(err.message.contains(needle), "{err:?}");
    }
    let ok_prose = bind("_/minimax-h3-image/generate", None, "", &mm_iface, mm_fn,
        &mk_terms(vec!["prompt=a portrait in {studio} light".into()], vec![])).await.unwrap();
    assert_eq!(ok_prose.payload["prompt"], json!("a portrait in {studio} light"));
}

#[tokio::test]
async fn cl1453_fail_fast_rejects_num_images_batch_size_and_incompatible_field_sets() {
    // Owner decision (2026-12-22) / cr-455 / cl-1453: undeclared top-level and nested fields,
    // unsupported single-image count fields (`num_images`, `batch_size`), and invalid ranges fail
    // fast in Calcifer binding (`request_payload_invalid`) before weight resolution or GPU dispatch.
    let klein_iface = api::builtins::find("flux-3-klein")
        .expect("flux-3-klein builtin")
        .interface();
    let klein_gen = klein_iface
        .callables
        .iter()
        .find(|c| c.name == "generate")
        .expect("flux-3-klein/generate callable");

    let dir = tempfile::tempdir().unwrap();
    let digest_a = api::ids::Digest::of(b"ref-a-webp");
    let digest_b = api::ids::Digest::of(b"ref-b-webp");
    let handle_a = api::ids::artifact_handle(&digest_a);
    let handle_b = api::ids::artifact_handle(&digest_b);
    let resolved_a = crate::artifacts::ResolvedArtifact {
        digest: digest_a,
        length: 128,
        media_type: "image/webp".into(),
        project_id: None,
        machine: Some("pod-a".into()),
        run_id: None,
        sent_id: None,
        output: None,
        lease_id: None,
        local_path: None,
    };
    let resolved_b = crate::artifacts::ResolvedArtifact {
        digest: digest_b,
        length: 128,
        media_type: "image/webp".into(),
        project_id: None,
        machine: Some("pod-a".into()),
        run_id: None,
        sent_id: None,
        output: None,
        lease_id: None,
        local_path: None,
    };
    let mk_terms = |input: Option<Map<String, Value>>, inputs: Vec<String>, assets: Vec<FileTerm>| Terms {
        input,
        inputs,
        input_text: None,
        assets,
        fidelities: vec![],
        loras: vec![],
        key: "cl1453-fail-fast".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips {
            dir: dir.path().join("clips"),
            home: platform::paths::Home::under(dir.path()),
        },
        project: None,
        artifacts: ArtifactResolver::Mock(vec![resolved_a.clone(), resolved_b.clone()]),
    };

    // 1. Single-image count fields (`num_images=2`, `0`, `null`, `batch_size=2`) fail fast on
    //    `_/flux.3-klein/generate` via both CLI terms and structured JSON payload.
    for (label, input, terms) in [
        ("num_images=2", None, vec!["prompt=a red fox".into(), "num_images=2".into()]),
        ("num_images=0", None, vec!["prompt=a red fox".into(), "num_images=0".into()]),
        ("num_images=null", None, vec!["prompt=a red fox".into(), "num_images=null".into()]),
        ("num_images:=null", None, vec!["prompt=a red fox".into(), "num_images:=null".into()]),
        (
            "json num_images:null",
            Some(serde_json::from_value(json!({"prompt": "a red fox", "num_images": null})).unwrap()),
            vec![],
        ),
        ("batch_size=2", None, vec!["prompt=a red fox".into(), "batch_size=2".into()]),
    ] {
        let err = bind(
            "_/flux.3-klein/generate",
            None,
            "",
            &klein_iface,
            klein_gen,
            &mk_terms(input, terms, vec![]),
        )
        .await
        .unwrap_err();
        assert_eq!(err.kind, Kind::Validation, "{label}: {err:?}");
        assert_eq!(err.code, "request_payload_invalid", "{label}: {err:?}");
        assert!(
            err.message.contains("outputs a single image")
                && (err.message.contains("num_images") || err.message.contains("batch_size")),
            "{label}: unexpected message: {}",
            err.message
        );
        assert!(
            err.next.iter().any(|n| n.contains("cozy run _/flux.3-klein/generate --describe")),
            "{label}: expected --describe guidance in next: {:?}",
            err.next
        );
    }

    // 2. Arbitrary incompatible field set-Y (top-level & nested unknown keys) fails immediately.
    for (label, terms, assets, expected_needle) in [
        ("top-level fps", vec!["prompt=fox".into(), "fps=24".into()], vec![], "fps"),
        ("top-level bogus_key", vec!["prompt=fox".into(), "bogus_key=x".into()], vec![], "bogus_key"),
        (
            "nested region unknown key",
            vec![
                "prompt=fox".into(),
                r#"regions:=[{"box":[0,0,1,1],"prompt":"sky","bogus_region":true}]"#.into(),
            ],
            vec![],
            "regions[0].bogus_region",
        ),
        (
            "nested prompt object unknown key",
            vec![r#"prompt:={"text":"fox","bogus_prompt":1}"#.into()],
            vec![],
            "prompt.bogus_prompt",
        ),
        (
            "nested prompt reference unknown key",
            vec![r#"prompt:={"text":"<a1>","references":[{"key":"a1","type":"image","file":"a1","bogus_ref":1}]}"#.into()],
            vec![FileTerm { name: Some("a1".into()), file: handle_a.clone() }],
            "prompt.references.0.bogus_ref",
        ),
        (
            "nested edit_frame unknown key",
            vec![
                "prompt=fox".into(),
                r#"edit_frame:={"x":0,"y":0,"w":1,"h":1,"bogus_frame":1}"#.into(),
            ],
            vec![],
            "bogus_frame",
        ),
        ("out-of-range steps=0", vec!["prompt=fox".into(), "steps=0".into()], vec![], "steps"),
        ("out-of-range megapixels=0", vec!["prompt=fox".into(), "megapixels=0".into()], vec![], "megapixels"),
        ("out-of-range guidance=-1", vec!["prompt=fox".into(), "guidance=-1".into()], vec![], "guidance"),
        ("invalid profile", vec!["prompt=fox".into(), "profile=turbo_bogus".into()], vec![], "profile"),
        ("retired attention_backend", vec!["prompt=fox".into(), "attention_backend=flash-attn3-fp8".into()], vec![], "retired"),
        ("invalid lora_mode", vec!["prompt=fox".into(), "lora_mode=bogus".into()], vec![], "lora_mode"),
    ] {
        let err = bind(
            "_/flux.3-klein/generate",
            None,
            "",
            &klein_iface,
            klein_gen,
            &mk_terms(None, terms, assets),
        )
        .await
        .unwrap_err();
        assert_eq!(err.kind, Kind::Validation, "{label}: {err:?}");
        assert_eq!(err.code, "request_payload_invalid", "{label}: {err:?}");
        assert!(
            err.message.contains(expected_needle),
            "{label}: expected `{expected_needle}` in: {}",
            err.message
        );
    }

    // 3. Retired fields still fire BEFORE unknown-field refusal (`option_retired`).
    for terms in [
        vec!["instructions=a red fox".into(), "bogus_key=x".into()],
        vec!["prompt=a red fox".into(), "face_identity=refine".into(), "bogus_key=x".into()],
    ] {
        let err = bind(
            "_/flux.3-klein/generate",
            None,
            "",
            &klein_iface,
            klein_gen,
            &mk_terms(None, terms, vec![]),
        )
        .await
        .unwrap_err();
        assert_eq!(err.kind, Kind::Usage);
        assert_eq!(err.code, "option_retired");
    }

    // 4. Valid requests (seed=0, ordered references, lora_mode, edit_frame, profile, attention_backend) pass cleanly.
    let ok = bind(
        "_/flux.3-klein/generate",
        None,
        "",
        &klein_iface,
        klein_gen,
        &mk_terms(
            None,
            vec![
                r#"prompt:={"text":"combine <a1> and <a2>","references":[{"key":"a1","type":"image","file":"a1","role":"edit"},{"key":"a2","type":"image","file":"a2","role":"reference"}]}"#.into(),
                "seed=0".into(),
                "steps=20".into(),
                "guidance=4.0".into(),
                "megapixels=1.0".into(),
                "lora_mode=bake".into(),
                "profile=fast".into(),
                "attention_backend=cudnn".into(),
                r#"edit_frame:={"x":-0.5,"y":0,"w":2,"h":1}"#.into(),
            ],
            vec![
                FileTerm { name: Some("a1".into()), file: handle_a },
                FileTerm { name: Some("a2".into()), file: handle_b },
            ],
        ),
    )
    .await
    .unwrap();
    assert!(ok.ignored.is_empty());
    assert_eq!(ok.payload["seed"], json!(0));
    assert_eq!(ok.payload["lora_mode"], json!("bake"));
    assert_eq!(ok.payload["profile"], json!("fast"));
    assert_eq!(ok.payload["attention_backend"], json!("cudnn"));
    assert_eq!(ok.payload["edit_frame"], json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}));
    assert_eq!(ok.payload["prompt"]["references"][0]["file"], json!(digest_a.to_string()));
    assert_eq!(ok.payload["prompt"]["references"][1]["file"], json!(digest_b.to_string()));

    // 5. MiniMax-H3 prompt reference audio metadata (`use_audio`, `voice_owner`) passes Calcifer
    //    bind validation cleanly (`cr-611`).
    let h3_iface = api::builtins::find("minimax-h3")
        .expect("minimax-h3")
        .interface();
    let h3_gen = h3_iface
        .callables
        .iter()
        .find(|c| c.name == "generate")
        .expect("minimax-h3/generate callable");
    let digest_vid = api::ids::Digest::of(b"ref-vid-mp4");
    let digest_aud = api::ids::Digest::of(b"ref-aud-wav");
    let handle_img = api::ids::artifact_handle(&digest_a);
    let handle_vid = api::ids::artifact_handle(&digest_vid);
    let handle_aud = api::ids::artifact_handle(&digest_aud);
    let h3_vid_res = crate::artifacts::ResolvedArtifact {
        digest: digest_vid,
        length: 64,
        media_type: "video/mp4".into(),
        project_id: None,
        machine: Some("pod-a".into()),
        run_id: None,
        sent_id: None,
        output: None,
        lease_id: None,
        local_path: None,
    };
    let h3_aud_res = crate::artifacts::ResolvedArtifact {
        digest: digest_aud,
        length: 64,
        media_type: "audio/wav".into(),
        project_id: None,
        machine: Some("pod-a".into()),
        run_id: None,
        sent_id: None,
        output: None,
        lease_id: None,
        local_path: None,
    };
    let h3_terms = Terms {
        input: Some(
            serde_json::from_value(json!({
                "prompt": {
                    "text": "<Hero> (S1) speaks in <Clip>.",
                    "references": [
                        { "key": "Hero", "type": "image", "file": "img_ref" },
                        { "key": "Clip", "type": "video", "file": "vid_ref", "use_audio": true },
                        { "key": "Voice", "type": "audio", "file": "aud_ref", "voice_owner": "Picture 1" }
                    ]
                },
                "hear_source_audio": true,
                "generate_audio": true
            }))
            .unwrap(),
        ),
        inputs: vec![],
        input_text: None,
        assets: vec![
            FileTerm { name: Some("img_ref".into()), file: handle_img },
            FileTerm { name: Some("vid_ref".into()), file: handle_vid },
            FileTerm { name: Some("aud_ref".into()), file: handle_aud },
        ],
        fidelities: vec![],
        loras: vec![],
        key: "cr611-prompt-ref-audio".into(),
        paths: BTreeMap::new(),
        digests: None,
        clips: Clips {
            dir: dir.path().join("clips"),
            home: platform::paths::Home::under(dir.path()),
        },
        project: None,
        artifacts: ArtifactResolver::Mock(vec![resolved_a.clone(), h3_vid_res, h3_aud_res]),
    };
    let h3_ok = bind(
        "_/minimax-h3/generate",
        None,
        "",
        &h3_iface,
        h3_gen,
        &h3_terms,
    )
    .await
    .expect("H3 prompt reference use_audio & voice_owner must pass Calcifer bind");
    assert_eq!(h3_ok.payload["prompt"]["references"][1]["use_audio"], json!(true));
    assert_eq!(h3_ok.payload["prompt"]["references"][2]["voice_owner"], json!("Picture 1"));
}

/// `cozy run minimax-h3/edit --lora vfx_edit=…` asks for that kind of edit: it goes out so, and the rewriter isn't asked for it.
#[tokio::test]
async fn a_lora_given_for_one_kind_of_edit_asks_for_that_kind() {
    let interface = api::builtins::find("minimax-h3").unwrap().interface();
    let edit = interface.callables.iter().find(|callable| callable.name == "edit").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let digest = api::ids::Digest::of(b"a clip");
    let clip = crate::artifacts::ResolvedArtifact {
        digest,
        length: 2048,
        media_type: "video/mp4".into(),
        project_id: None,
        machine: None,
        run_id: None,
        sent_id: None,
        output: None,
        lease_id: None,
        local_path: None,
    };
    for (lora, asked, kind) in [
        (Some("motion_transfer=author/look@1.0,0.7"), None, Some("motion_transfer")),
        (Some("motion_transfer=author/look@1.0,0.7"), Some("edit=vfx_edit"), Some("vfx_edit")),
        (Some("motion_transfer=author/look@1.0,0"), None, Some("motion_transfer")),
        (Some("motion_transfer=author/look@1.0"), Some("model.vfx_edit=author/glow@1.0"), None),
        (None, None, None),
    ] {
        let terms = Terms {
            input: None,
            inputs: std::iter::once("prompt=Make it red.").chain(asked).map(str::to_owned).collect(),
            input_text: None,
            assets: vec![FileTerm { name: Some("plate".into()), file: api::ids::artifact_handle(&digest) }],
            fidelities: vec![],
            loras: lora.into_iter().map(str::to_owned).collect(),
            key: "key".into(),
            paths: BTreeMap::new(),
            digests: None,
            clips: Clips { dir: dir.path().join("clips"), home: platform::paths::Home::under(dir.path()) },
            project: None,
            artifacts: ArtifactResolver::Mock(vec![clip.clone()]),
        };
        let bound = bind("_/minimax-h3/edit", None, "", &interface, edit, &terms).await.unwrap();
        let left = api::param_inference::collect_inferable_params(edit, &bound.payload, &bound.explicit_fields);
        assert_eq!(left.iter().any(|field| field.name == "edit"), kind.is_none(), "{lora:?} {asked:?}");
        if let Some(kind) = kind {
            assert_eq!(bound.payload["edit"], kind);
        }
    }
}
