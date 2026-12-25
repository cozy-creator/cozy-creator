#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use cozy_plugin_spec::{
    AspectRatio, AudioArtifact, CanvasInput, CanvasPolicy, FieldConstraint, FieldType,
    ImageArtifact, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, NativeRewriterSpec,
    OutputArtifact, OutputKind, PACKAGE_FORMAT, PromptInput, PromptingSpec, ResolvedStagedMedia,
    RetiredFieldSpec, RuntimeKind, SchemaError, SlotKind, SlotSpec, StagedInputs, StagedMedia,
    TextArtifact, VideoArtifact, entrypoint_spec,
};
use serde_json::{Value, json};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "FLUX.3 Klein text-to-image and reference editing with up to ten ordered pictures.",
    retired(
        "keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt instead.",
        "legacy_cfg" => "Use `guidance` instead of `legacy_cfg`."
    ),
    canvas(grid = 32, min_side = 64, max_side = 4096, max_mp = 4.0, default_mp = 4.0)
)]
pub struct Flux3KleinInputs {
    #[cozy(
        doc = "Natural visual prompt with optional staged image mentions.",
        default,
        staged_media(image),
        max_items = 10
    )]
    pub prompt: PromptInput,

    #[cozy(flatten)]
    pub canvas: CanvasInput,

    #[cozy(
        doc = "Denoising step count.",
        alias = "step_count",
        default = 50,
        range(1..=100)
    )]
    pub steps: u32,

    #[cozy(
        doc = "Classifier-free guidance scale.",
        alias = "cfg",
        alias = "cfg_scale",
        default = 4.0,
        range(0.0..=20.0)
    )]
    pub guidance: f64,

    #[cozy(
        doc = "Quality preset.",
        default = "standard",
        choices("draft", "standard", "full")
    )]
    pub quality: String,

    #[cozy(
        doc = "Number of images to synthesize in parallel.",
        default = 1,
        choices(1, 2, 4)
    )]
    pub batch_size: i64,

    #[cozy(
        doc = "Optional extra reference images outside inline prompt mentions.",
        default,
        staged_media(image),
        max_items = 4
    )]
    pub reference_images: Vec<StagedMedia>,

    #[cozy(doc = "Optional inpainting mask image.", staged_media(image))]
    pub edit_mask: Option<StagedMedia>,

    #[cozy(doc = "Optional negative prompt.")]
    pub negative_prompt: Option<String>,

    #[cozy(doc = "Optional deterministic RNG seed.")]
    pub seed: Option<u64>,

    #[cozy(doc = "Output image container format.", default = ImageFormat::Png)]
    pub output_format: ImageFormat,

    #[cozy(doc = "Enable native prompt drafting.", default = true)]
    pub prompt_drafting: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "retake",
    summary = "Redo a time span of a video with synchronized audio."
)]
pub struct VideoRetakeInputs {
    #[cozy(doc = "Source video take.", staged_media(video))]
    pub video: StagedMedia,

    #[cozy(doc = "Optional guide audio track.", staged_media(audio))]
    pub audio_input: Option<StagedMedia>,

    #[cozy(doc = "Start time in seconds.", range(0.0..=3600.0))]
    pub start_s: f64,

    #[cozy(doc = "End time in seconds.", range(0.0..=3600.0))]
    pub end_s: f64,
}

const FLUX3_KLEIN_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Transformer,
        required: true,
        lora_target: Some("transformer"),
        default_ref: Some("black-forest-labs/flux-3-klein-base@0.1.0"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        lora_target: None,
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        lora_target: None,
        default_ref: Some("black-forest-labs/flux-3-klein-upsampler@0.2.0"),
        ..SlotSpec::EMPTY
    },
];

const FLUX3_KLEIN_ENTRYPOINTS: &[cozy_plugin_spec::EntrypointSpec] =
    &[entrypoint_spec::<Flux3KleinInputs>(OutputKind::Image)];

const FLUX3_KLEIN_RETIRED: &[RetiredFieldSpec] = &[RetiredFieldSpec {
    name: "keep_unchanged",
    reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt instead.",
}];

const FLUX3_KLEIN_SPEC: ModelSpec = ModelSpec {
    id: "flux.3-klein",
    aliases: &["_/flux-3-klein", "flux3-klein"],
    release: "0.13.2",
    revision: 3,
    updated_at: "2026-12-18T12:00:00Z",
    title: "FLUX.3 Klein",
    summary: "Cozy text-to-image and reference editing with FLUX.3 Klein, distilled and base.",
    runtime: RuntimeKind::Strassen,
    family: "",
    application: "flux_3_klein:app",
    entrypoints: FLUX3_KLEIN_ENTRYPOINTS,
    slots: FLUX3_KLEIN_SLOTS,
    parallel_degrees: &[1, 2],
    canvas: Some(CanvasPolicy {
        grid: 32,
        min_side: 64,
        max_side: 4096,
        max_mp: 4.0,
        default_mp: 4.0,
    }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        capabilities: &["t2i", "edit"],
        styles: &["realistic"],
        supports_negative: true,
        recommended: None,
        native_rewriter: Some(NativeRewriterSpec {
            label: "FLUX.3 Klein Upsampler",
            description: "FLUX.3 Klein native Qwen3.5-9B prompt upsampler",
            temperature: 0.45,
            max_tokens: 768,
            top_p: Some(0.9),
            top_k: Some(40),
            thinking: Some(false),
            ..NativeRewriterSpec::DEFAULT
        }),
    },
    prompt_guide: None,
    recipes: &[],
    retired_fields: FLUX3_KLEIN_RETIRED,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};

fn sample_staged_inputs() -> StagedInputs {
    StagedInputs::new()
        .with(ResolvedStagedMedia {
            id: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            kind: MediaKind::Image,
            media_type: "image/png".into(),
            byte_len: 204_800,
            sha256: Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into()),
            width: Some(1024),
            height: Some(1024),
            duration_s: None,
            path: None,
        })
        .with(ResolvedStagedMedia {
            id: "stage_mask_01".into(),
            kind: MediaKind::Image,
            media_type: "image/png".into(),
            byte_len: 12_345,
            sha256: None,
            width: Some(1024),
            height: Some(1024),
            duration_s: None,
            path: None,
        })
        .with(ResolvedStagedMedia {
            id: "stage_video_take_01".into(),
            kind: MediaKind::Video,
            media_type: "video/mp4".into(),
            byte_len: 8_388_608,
            sha256: None,
            width: Some(1920),
            height: Some(1080),
            duration_s: Some(5.0),
            path: None,
        })
        .with(ResolvedStagedMedia {
            id: "stage_audio_guide_01".into(),
            kind: MediaKind::Audio,
            media_type: "audio/wav".into(),
            byte_len: 441_000,
            sha256: None,
            width: None,
            height: None,
            duration_s: Some(5.0),
            path: None,
        })
}

#[test]
fn full_roundtrip_resolve_staged_and_exhaustive_into_fields() {
    let img_id = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let payload = json!({
        "prompt": {
            "text": "Put <hero> on a sunlit alpine ridge at golden hour.",
            "references": [
                {
                    "name": "hero",
                    "media": img_id,
                    "role": "subject"
                }
            ]
        },
        "aspect_ratio": "16:9",
        "megapixels": 2.0,
        "steps": 28,
        "guidance": 4.5,
        "quality": "full",
        "batch_size": 2,
        "reference_images": [img_id],
        "edit_mask": { "id": "stage_mask_01", "kind": "image" },
        "negative_prompt": "blurry, watermark",
        "seed": 42,
        "output_format": "webp",
        "prompt_drafting": false
    });

    let mut parsed = Flux3KleinInputs::from_wire_value(payload).expect("valid payload parses");
    let staged = sample_staged_inputs();
    parsed
        .resolve_staged(&staged)
        .expect("staged media references resolve cleanly");

    // Exhaustive destructuring: under `#![deny(unused_variables)]`, leaving ANY field unused
    // or forgetting to bind a declared field is a compile error.
    let Flux3KleinInputsFields {
        prompt,
        canvas,
        steps,
        guidance,
        quality,
        batch_size,
        reference_images,
        edit_mask,
        negative_prompt,
        seed,
        output_format,
        prompt_drafting,
    } = parsed.into_fields();

    assert_eq!(
        prompt.text,
        "Put <hero> on a sunlit alpine ridge at golden hour."
    );
    assert_eq!(prompt.references.len(), 1);
    assert!(prompt.references[0].media.is_resolved());
    assert_eq!(
        prompt.references[0].media.resolved().unwrap().width,
        Some(1024)
    );

    let policy = Flux3KleinInputs::CANVAS.expect("canvas policy present");
    let (w, h) = canvas.resolve(&policy).expect("canvas resolves");
    assert_eq!(w % policy.grid, 0);
    assert_eq!(h % policy.grid, 0);
    assert!(w > h);
    assert!(f64::from(w) * f64::from(h) <= policy.max_mp * 1_000_000.0);

    assert_eq!(steps, 28);
    assert_eq!(guidance, 4.5);
    assert_eq!(quality, "full");
    assert_eq!(batch_size, 2);
    assert_eq!(reference_images.len(), 1);
    assert!(reference_images[0].is_resolved());
    assert_eq!(
        edit_mask.as_ref().and_then(|m| m.resolved()).unwrap().id,
        "stage_mask_01"
    );
    assert_eq!(negative_prompt.as_deref(), Some("blurry, watermark"));
    assert_eq!(seed, Some(42));
    assert_eq!(output_format, ImageFormat::Webp);
    assert!(!prompt_drafting);
}

#[test]
fn defaults_apply_when_optional_fields_are_omitted() {
    let parsed = Flux3KleinInputs::from_wire_value(json!({})).expect("all defaults parse");
    let Flux3KleinInputsFields {
        prompt,
        canvas,
        steps,
        guidance,
        quality,
        batch_size,
        reference_images,
        edit_mask,
        negative_prompt,
        seed,
        output_format,
        prompt_drafting,
    } = parsed.into_fields();

    assert_eq!(prompt, PromptInput::default());
    assert_eq!(canvas, CanvasInput::default());
    assert_eq!(steps, 50);
    assert_eq!(guidance, 4.0);
    assert_eq!(quality, "standard");
    assert_eq!(batch_size, 1);
    assert!(reference_images.is_empty());
    assert!(edit_mask.is_none());
    assert!(negative_prompt.is_none());
    assert!(seed.is_none());
    assert_eq!(output_format, ImageFormat::Png);
    assert!(prompt_drafting);
}

#[test]
fn strict_unknown_field_rejection_and_non_object_refusal() {
    let err = Flux3KleinInputs::from_wire_value(json!({
        "prompt": "a red fox",
        "unexpected_knob": true
    }))
    .unwrap_err();
    assert_eq!(
        err,
        SchemaError::UnknownField {
            entrypoint: "generate",
            field: "unexpected_knob".into(),
        }
    );

    let non_obj = Flux3KleinInputs::from_wire_value(json!(["not", "an", "object"])).unwrap_err();
    assert_eq!(
        non_obj,
        SchemaError::ExpectedObject {
            entrypoint: "generate",
        }
    );
}

#[test]
fn retired_fields_fail_loudly_with_explicit_reason() {
    let err = Flux3KleinInputs::from_wire_value(json!({
        "prompt": "keep the jacket",
        "keep_unchanged": true
    }))
    .unwrap_err();
    match err {
        SchemaError::RetiredField {
            entrypoint,
            field,
            reason,
        } => {
            assert_eq!(entrypoint, "generate");
            assert_eq!(field, "keep_unchanged");
            assert!(
                reason.contains("<edit:name>"),
                "unexpected reason: {reason}"
            );
        }
        other => panic!("expected RetiredField, got {other:?}"),
    }

    let err2 = Flux3KleinInputs::from_wire_value(json!({
        "legacy_cfg": 7.5,
        "also_unknown": 1
    }))
    .unwrap_err();
    assert!(matches!(
        err2,
        SchemaError::RetiredField { ref field, .. } if field == "legacy_cfg"
    ));

    // ModelSpec-level check also refuses retired fields loudly.
    let spec_err = FLUX3_KLEIN_SPEC
        .check_retired_field(Some("generate"), "keep_unchanged")
        .unwrap_err();
    assert!(matches!(spec_err, SchemaError::RetiredField { .. }));
    assert!(
        FLUX3_KLEIN_SPEC
            .check_retired_field(Some("generate"), "guidance")
            .is_ok()
    );
}

#[test]
fn aliases_accepted_and_duplicate_canonical_plus_alias_rejected() {
    let parsed = Flux3KleinInputs::from_wire_value(json!({
        "prompt": "sunlit forest",
        "step_count": 24,
        "cfg_scale": 6.5
    }))
    .expect("aliases parse");
    assert_eq!(parsed.steps, 24);
    assert_eq!(parsed.guidance, 6.5);

    let parsed2 = Flux3KleinInputs::from_wire_value(json!({
        "cfg": 3.5
    }))
    .expect("first alias parses");
    assert_eq!(parsed2.guidance, 3.5);

    let dup = Flux3KleinInputs::from_wire_value(json!({
        "guidance": 4.0,
        "cfg": 5.0
    }))
    .unwrap_err();
    assert_eq!(
        dup,
        SchemaError::DuplicateField {
            entrypoint: "generate",
            field: "guidance".into(),
        }
    );
}

#[test]
fn validates_ranges_finiteness_choices_and_max_items() {
    // Integer out of range
    let err = Flux3KleinInputs::from_wire_value(json!({ "steps": 0 })).unwrap_err();
    assert_eq!(
        err,
        SchemaError::OutOfRangeI64 {
            field: "steps".into(),
            value: 0,
            min: 1,
            max: 100,
        }
    );

    let err = Flux3KleinInputs::from_wire_value(json!({ "steps": 101 })).unwrap_err();
    assert!(matches!(err, SchemaError::OutOfRangeI64 { value: 101, .. }));

    // Float out of range
    let err = Flux3KleinInputs::from_wire_value(json!({ "guidance": -0.1 })).unwrap_err();
    assert!(matches!(err, SchemaError::OutOfRangeF64 { .. }));

    let err = Flux3KleinInputs::from_wire_value(json!({ "guidance": 20.5 })).unwrap_err();
    assert!(matches!(err, SchemaError::OutOfRangeF64 { .. }));

    // Non-finite float via direct struct validation
    let mut manual = Flux3KleinInputs::from_wire_value(json!({})).unwrap();
    manual.guidance = f64::NAN;
    assert!(matches!(
        manual.validate(),
        Err(SchemaError::NonFiniteNumber { ref field, .. }) if field == "guidance"
    ));
    manual.guidance = f64::INFINITY;
    assert!(matches!(
        manual.validate(),
        Err(SchemaError::NonFiniteNumber { ref field, .. }) if field == "guidance"
    ));

    // String choice mismatch
    let err = Flux3KleinInputs::from_wire_value(json!({ "quality": "ultra" })).unwrap_err();
    assert_eq!(
        err,
        SchemaError::InvalidChoiceStr {
            field: "quality".into(),
            value: "ultra".into(),
            choices: &["draft", "standard", "full"],
        }
    );

    // Integer choice mismatch
    let err = Flux3KleinInputs::from_wire_value(json!({ "batch_size": 3 })).unwrap_err();
    assert_eq!(
        err,
        SchemaError::InvalidChoiceI64 {
            field: "batch_size".into(),
            value: 3,
            choices: &[1, 2, 4],
        }
    );

    // max_items exceeded on Vec<StagedMedia>
    let err = Flux3KleinInputs::from_wire_value(json!({
        "reference_images": ["ref_1", "ref_2", "ref_3", "ref_4", "ref_5"]
    }))
    .unwrap_err();
    assert_eq!(
        err,
        SchemaError::TooManyItems {
            field: "reference_images".into(),
            count: 5,
            max_items: 4,
        }
    );

    // max_items exceeded on PromptInput.references
    let refs: Vec<Value> = (0..11)
        .map(|i| json!({ "name": format!("img_{i}"), "media": format!("stage_img_{i}") }))
        .collect();
    let err = Flux3KleinInputs::from_wire_value(json!({
        "prompt": { "text": "too many refs", "references": refs }
    }))
    .unwrap_err();
    assert_eq!(
        err,
        SchemaError::TooManyItems {
            field: "prompt".into(),
            count: 11,
            max_items: 10,
        }
    );
}

#[test]
fn staged_media_rejects_data_uris_raw_paths_and_kind_mismatches() {
    let forbidden_refs = [
        "data:image/png;base64,iVBORw0KGgo=",
        "DATA:image/jpeg;base64,AAAA",
        "/etc/passwd",
        "../../secret.png",
        "./local.png",
        "~/Desktop/photo.png",
        "file:///tmp/photo.png",
        "https://example.com/image.png",
        "C:\\Users\\alice\\photo.png",
        "C:photo.png",
        "",
    ];

    for bad in forbidden_refs {
        // Rejected through derived ModelInputs wire parser
        let err = Flux3KleinInputs::from_wire_value(json!({
            "edit_mask": bad
        }))
        .unwrap_err();
        assert!(
            matches!(err, SchemaError::InvalidStagedMediaRef { .. }),
            "expected InvalidStagedMediaRef for {bad:?}, got {err:?}"
        );

        // Rejected inside PromptInput references
        let prompt_err = Flux3KleinInputs::from_wire_value(json!({
            "prompt": {
                "text": "edit <ref>",
                "references": [{ "name": "ref", "media": bad }]
            }
        }))
        .unwrap_err();
        assert!(
            matches!(prompt_err, SchemaError::InvalidStagedMediaRef { .. }),
            "expected InvalidStagedMediaRef in prompt ref for {bad:?}, got {prompt_err:?}"
        );

        // Rejected via standalone serde Deserialize on StagedMedia
        let serde_res: Result<StagedMedia, _> = serde_json::from_value(json!(bad));
        assert!(
            serde_res.is_err(),
            "serde Deserialize must reject forbidden staged media ref {bad:?}"
        );
    }

    // Unresolved staged ref fails cleanly
    let staged = sample_staged_inputs();
    let mut missing = Flux3KleinInputs::from_wire_value(json!({
        "edit_mask": "stage_missing_999"
    }))
    .unwrap();
    assert_eq!(
        missing.resolve_staged(&staged).unwrap_err(),
        SchemaError::UnresolvedStagedMedia {
            field: "edit_mask".into(),
            id: "stage_missing_999".into(),
            expected_kind: MediaKind::Image,
        }
    );

    // MediaKind mismatch (passing a staged video to an image field) fails cleanly
    let mut wrong_kind = Flux3KleinInputs::from_wire_value(json!({
        "edit_mask": "stage_video_take_01"
    }))
    .unwrap();
    assert_eq!(
        wrong_kind.resolve_staged(&staged).unwrap_err(),
        SchemaError::StagedMediaKindMismatch {
            field: "edit_mask".into(),
            id: "stage_video_take_01".into(),
            expected: MediaKind::Image,
            actual: MediaKind::Video,
        }
    );

    // Video + Audio staged resolution succeeds on VideoRetakeInputs
    let mut retake = VideoRetakeInputs::from_wire_value(json!({
        "video": "stage_video_take_01",
        "audio_input": "stage_audio_guide_01",
        "start_s": 1.0,
        "end_s": 4.0
    }))
    .expect("retake inputs parse");
    retake
        .resolve_staged(&staged)
        .expect("video + audio staged media resolve");
    let VideoRetakeInputsFields {
        video,
        audio_input,
        start_s,
        end_s,
    } = retake.into_fields();
    assert_eq!(video.kind(), Some(MediaKind::Video));
    assert_eq!(audio_input.unwrap().kind(), Some(MediaKind::Audio));
    assert_eq!(start_s, 1.0);
    assert_eq!(end_s, 4.0);
}

#[test]
fn emits_canonical_cozy_package_1_manifest_json() {
    assert!(FLUX3_KLEIN_SPEC.matches_id("flux.3-klein"));
    assert!(FLUX3_KLEIN_SPEC.matches_id("_/flux.3-klein"));
    assert!(FLUX3_KLEIN_SPEC.matches_id("flux-3-klein"));
    assert!(FLUX3_KLEIN_SPEC.matches_id("flux3-klein"));
    assert!(!FLUX3_KLEIN_SPEC.matches_id("flux-2"));

    let manifest = FLUX3_KLEIN_SPEC.to_package_manifest_json();
    let obj = manifest.as_object().expect("manifest is JSON object");

    // Canonical cozy.package/1 format only — zero legacy cozy.package.interface/1 keys.
    assert_eq!(manifest["format"], PACKAGE_FORMAT);
    assert_eq!(manifest["package"], "_/flux.3-klein");
    assert_eq!(manifest["release"], "0.13.2");
    assert_eq!(manifest["family"], "flux.3-klein");

    let allowed_top_level = [
        "format",
        "package",
        "release",
        "cozy",
        "family",
        "module",
        "kernels",
        "summary",
        "functions",
        "prompting",
        "recipes",
        "retired_fields",
    ];
    for key in obj.keys() {
        assert!(
            allowed_top_level.contains(&key.as_str()),
            "unexpected top-level key `{key}` in cozy.package/1 manifest"
        );
    }
    assert!(!obj.contains_key("entrypoints"));
    assert!(!obj.contains_key("application"));
    assert!(!obj.contains_key("schema"));

    // Functions array checks
    let functions = manifest["functions"].as_array().expect("functions array");
    assert_eq!(functions.len(), 1);
    let func = &functions[0];
    assert_eq!(func["name"], "generate");
    assert!(func.get("invocable").is_none(), "no legacy invocable block");
    assert_eq!(func["prompting"], "default");
    assert_eq!(func["canvas"]["grid"], 32);
    assert_eq!(func["parallel_degrees"], json!([1, 2]));
    assert_eq!(
        func["retired_fields"]["keep_unchanged"],
        "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt instead."
    );

    // Slots emitted cleanly
    let models = func["models"].as_array().expect("models array");
    assert_eq!(models.len(), 3);
    assert_eq!(models[0]["slot"], "model");
    assert_eq!(models[0]["path"], "generate.models.model");
    assert_eq!(models[0]["loras"], json!(["transformer"]));
    assert_eq!(models[2]["on_demand"], true);

    // Flattened + direct fields all present in both `ModelInputs::FIELDS` and manifest JSON
    let field_names: Vec<&str> = Flux3KleinInputs::FIELDS.iter().map(|f| f.name).collect();
    for expected in [
        "prompt",
        "steps",
        "guidance",
        "quality",
        "batch_size",
        "reference_images",
        "edit_mask",
        "negative_prompt",
        "seed",
        "output_format",
        "prompt_drafting",
        "width",
        "height",
        "aspect_ratio",
        "megapixels",
    ] {
        assert!(
            field_names.contains(&expected),
            "missing `{expected}` in FIELDS: {field_names:?}"
        );
    }

    let req_fields = func["request"]["fields"]
        .as_array()
        .expect("request.fields");
    assert_eq!(req_fields.len(), Flux3KleinInputs::FIELDS.len());

    let prompt_field = req_fields.iter().find(|f| f["name"] == "prompt").unwrap();
    assert_eq!(prompt_field["type"]["prompt"]["kinds"], json!(["image"]));
    assert_eq!(prompt_field["type"]["prompt"]["max"], 10);
    assert_eq!(
        prompt_field["type"]["prompt"]["promote_edit_to_front"],
        true
    );

    let guidance_field = req_fields.iter().find(|f| f["name"] == "guidance").unwrap();
    assert_eq!(guidance_field["constraints"]["ge"], 0.0);
    assert_eq!(guidance_field["constraints"]["le"], 20.0);
    assert_eq!(
        guidance_field["extra"]["aliases"],
        json!(["cfg", "cfg_scale"])
    );

    let quality_field = req_fields.iter().find(|f| f["name"] == "quality").unwrap();
    assert_eq!(
        quality_field["type"]["literal"],
        json!(["draft", "standard", "full"])
    );

    let seed_field = req_fields.iter().find(|f| f["name"] == "seed").unwrap();
    assert_eq!(
        seed_field["type"],
        json!({ "union": ["null", { "input": "seed" }] })
    );

    // Verify `FieldConstraint` static metadata on `Flux3KleinInputs::FIELDS`
    let steps_spec = Flux3KleinInputs::FIELDS
        .iter()
        .find(|f| f.name == "steps")
        .unwrap();
    assert_eq!(steps_spec.ty, FieldType::U64);
    assert_eq!(steps_spec.aliases, &["step_count"]);
    assert!(
        steps_spec
            .constraints
            .contains(&FieldConstraint::RangeI64 { min: 1, max: 100 })
    );

    // Prompting section satisfies cozy.package/1 static invariants
    let profile = &manifest["prompting"]["default"]["default"];
    assert_eq!(profile["dialect"], "natural");
    assert_eq!(profile["supports_negative_prompt"], true);
    assert!(profile["rules"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(profile["native_rewriter"]["max_tokens"], 768);
    assert_eq!(profile["native_rewriter"]["thinking"], false);
}

#[test]
fn aspect_ratio_canvas_and_model_output_roundtrip() {
    let ar = AspectRatio::parse("16:9").expect("valid aspect ratio");
    assert_eq!(ar.as_str(), "16:9");
    assert!((ar.ratio() - (16.0 / 9.0)).abs() < 1e-9);
    assert!(AspectRatio::parse("0:9").is_err());
    assert!(AspectRatio::parse("16x9").is_err());

    let out = ModelOutput::Multi {
        artifacts: vec![
            OutputArtifact::Image(ImageArtifact {
                id: "out_img_1".into(),
                format: ImageFormat::Png,
                width: 1024,
                height: 1024,
                seed: Some(7),
                prompt: Some("fox".into()),
                byte_len: 1024,
                sha256: None,
            }),
            OutputArtifact::Video(VideoArtifact {
                id: "out_vid_1".into(),
                media_type: "video/mp4".into(),
                width: 1280,
                height: 720,
                fps: 24.0,
                frame_count: 120,
                has_audio: true,
                seed: Some(7),
                prompt: None,
                byte_len: 4096,
                sha256: None,
            }),
            OutputArtifact::Audio(AudioArtifact {
                id: "out_aud_1".into(),
                media_type: "audio/wav".into(),
                sample_rate: 48_000,
                channels: 2,
                duration_s: 5.0,
                seed: None,
                prompt: None,
                byte_len: 2048,
                sha256: None,
            }),
            OutputArtifact::Text(TextArtifact {
                text: "enhanced prompt".into(),
                finish_reason: Some("stop".into()),
                prompt_tokens: Some(12),
                completion_tokens: Some(34),
            }),
        ],
    };

    assert_eq!(out.kind(), OutputKind::Multi);
    let encoded = serde_json::to_value(&out).expect("ModelOutput serializes");
    assert_eq!(encoded["kind"], "multi");
    assert_eq!(encoded["artifacts"].as_array().unwrap().len(), 4);
    let decoded: ModelOutput = serde_json::from_value(encoded).expect("ModelOutput deserializes");
    assert_eq!(decoded, out);

    // Also verify missing required field error and partial canvas width/height refusal.
    let missing = VideoRetakeInputs::from_wire_value(json!({
        "start_s": 0.0,
        "end_s": 2.0
    }))
    .unwrap_err();
    assert_eq!(
        missing,
        SchemaError::MissingField {
            entrypoint: "retake",
            field: "video",
        }
    );

    let partial_canvas = Flux3KleinInputs::from_wire_value(json!({
        "width": 1024
    }))
    .unwrap_err();
    assert!(matches!(partial_canvas, SchemaError::InvalidCanvas { .. }));
}
