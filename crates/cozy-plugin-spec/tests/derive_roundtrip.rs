#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use cozy_plugin_spec::{
    AspectRatio, AudioArtifact, CanvasInput, CanvasPolicy, ChoiceOptionSpec, DefaultValue,
    FieldConstraint, FieldType, ImageArtifact, ImageFormat, InputFieldSchema, MediaKind,
    ModelChoice, ModelInputs, ModelOutput, ModelSpec, NativeRewriterSpec, OutputArtifact, PromptForm,
    OutputKind, PACKAGE_FORMAT, PromptInput, PromptingSpec, ResolvedStagedMedia, RetiredFieldSpec,
    RuntimeKind, SchemaError, SlotKind, SlotSpec, StagedInputs, StagedMedia, TextArtifact,
    VideoArtifact, entrypoint_spec,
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

    #[cozy(doc = "The distilled model.", default = true)]
    pub turbo: bool,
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
        form: Some(PromptForm::Words),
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
        "turbo": false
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
        turbo,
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
    assert!(!turbo);
}

/// A package hands the prompt it got on to another one as it reads it: written out, it reads the same.
#[test]
fn a_prompt_with_a_characters_sheets_reads_back_as_it_was_written() {
    let sheet = |which: &str| {
        json!({"key": which, "type": "image", "file": format!("mara-{which}"), "asset_type": "character", "role": "reference",
               "metadata": {"character_id": "mara", "look_id": "default", "take_id": "t1", "sheet": which, "joined": true}})
    };
    let sent = json!({"text": "Mara (<image1>, <image2>) at sea.", "references": [sheet("face"), sheet("body")]});
    let read = PromptInput::from_wire_value("prompt", sent).expect("as Calcifer sends it");
    let whose: Vec<_> = read.references.iter().map(|r| r.character_sheet.clone().map(|s| (s.character_id, s.sheet, s.joined))).collect();
    assert_eq!(whose, ["face", "body"].map(|which| Some(("mara".to_owned(), which.to_owned(), true))));
    let written = serde_json::to_value(&read).expect("a prompt can be written out");
    assert_eq!(PromptInput::from_wire_value("prompt", written).expect("as it was written"), read);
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
        turbo,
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
    assert!(turbo);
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
    assert_eq!(manifest["family"], "flux.3-klein");

    let allowed_top_level = [
        "format",
        "package",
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
        "turbo",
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ModelChoice)]
enum AudioModeChoice {
    #[default]
    #[cozy(label = "Keep Original", description = "Preserve source audio track")]
    Original,
    #[cozy(label = "Generate Audio")]
    GenerateNew,
    #[cozy(rename = "2160p", label = "4K Audio Preset")]
    Uhd4k,
    Mute,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ModelChoice)]
enum PlainQualityChoice {
    Draft,
    #[default]
    Standard,
    Full,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "choice_demo", summary = "Typed ModelChoice round-trip test.")]
struct ChoiceDemoInputs {
    #[cozy(choice)]
    required_mode: AudioModeChoice,
    #[cozy(choice, default)]
    default_mode: AudioModeChoice,
    #[cozy(
        choice,
        default,
        extra_json = r#"{"label":"Audio","options":{"original":{"words":"Source Audio"},"mute":{"words":"Silent"}}}"#
    )]
    merged_extra_mode: AudioModeChoice,
    #[cozy(choice, default = "2160p")]
    str_default_mode: AudioModeChoice,
    #[cozy(choice, default = AudioModeChoice::GenerateNew)]
    variant_default_mode: AudioModeChoice,
    #[cozy(choice)]
    opt_mode: Option<AudioModeChoice>,
    #[cozy(choice, default = None)]
    opt_none_mode: Option<AudioModeChoice>,
    #[cozy(choice, default, max_items = 3)]
    modes: Vec<AudioModeChoice>,
    #[cozy(choice)]
    opt_modes: Option<Vec<AudioModeChoice>>,
    #[cozy(choice, default)]
    quality: PlainQualityChoice,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "legacy_parity", summary = "Legacy String choices parity reference.")]
struct LegacyStringChoiceInputs {
    #[cozy(default = "standard", choices("draft", "standard", "full"))]
    quality: String,
    #[cozy(choices("draft", "standard", "full"))]
    opt_quality: Option<String>,
    #[cozy(default, choices("draft", "standard", "full"))]
    qualities: Vec<String>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "typed_parity", summary = "Typed ModelChoice parity check.")]
struct TypedChoiceParityInputs {
    #[cozy(choice, default)]
    quality: PlainQualityChoice,
    #[cozy(choice)]
    opt_quality: Option<PlainQualityChoice>,
    #[cozy(choice, default)]
    qualities: Vec<PlainQualityChoice>,
}

#[test]
fn model_choice_enum_roundtrip_rename_defaults_collections_and_wire_parity() {
    // 1. Direct ModelChoice trait, inherent const as_wire_str, InputFieldSchema, and serde round-trip.
    assert_eq!(
        AudioModeChoice::CHOICES,
        &["original", "generate_new", "2160p", "mute"]
    );
    assert_eq!(AudioModeChoice::DEFAULT_WIRE, Some("original"));
    assert!(AudioModeChoice::IS_MODEL_CHOICE);
    assert!(!String::IS_MODEL_CHOICE);
    assert_eq!(
        AudioModeChoice::OPTION_META,
        &[
            ChoiceOptionSpec {
                value: "original",
                label: Some("Keep Original"),
                description: Some("Preserve source audio track"),
            },
            ChoiceOptionSpec {
                value: "generate_new",
                label: Some("Generate Audio"),
                description: None,
            },
            ChoiceOptionSpec {
                value: "2160p",
                label: Some("4K Audio Preset"),
                description: None,
            },
        ]
    );
    assert_eq!(AudioModeChoice::Original.as_wire_str(), "original");
    assert_eq!(AudioModeChoice::GenerateNew.as_wire_str(), "generate_new");
    assert_eq!(AudioModeChoice::Uhd4k.as_wire_str(), "2160p");
    assert_eq!(AudioModeChoice::Mute.as_wire_str(), "mute");

    assert_eq!(
        AudioModeChoice::from_wire_str("audio", "2160p").unwrap(),
        AudioModeChoice::Uhd4k
    );
    assert_eq!(
        AudioModeChoice::from_wire_str("audio", "bogus").unwrap_err(),
        SchemaError::InvalidChoiceStr {
            field: "audio".into(),
            value: "bogus".into(),
            choices: AudioModeChoice::CHOICES,
        }
    );
    assert_eq!(
        serde_json::to_value(AudioModeChoice::GenerateNew).unwrap(),
        json!("generate_new")
    );
    assert_eq!(
        serde_json::from_value::<AudioModeChoice>(json!("2160p")).unwrap(),
        AudioModeChoice::Uhd4k
    );
    assert_eq!(
        serde_json::from_str::<AudioModeChoice>("\"generate_new\"").unwrap(),
        AudioModeChoice::GenerateNew
    );
    assert_eq!(
        serde_json::from_str::<AudioModeChoice>("\"\\u0032160p\"").unwrap(),
        AudioModeChoice::Uhd4k
    );
    assert!(serde_json::from_value::<AudioModeChoice>(json!("invalid")).is_err());
    assert!(serde_json::from_value::<AudioModeChoice>(json!(42)).is_err());
    assert_eq!(
        AudioModeChoice::field_type_json(),
        json!({ "literal": ["original", "generate_new", "2160p", "mute"] })
    );
    assert_eq!(
        AudioModeChoice::parse_wire_field("audio", json!("mute")).unwrap(),
        AudioModeChoice::Mute
    );

    // 2. Defaults & exact lossless wire round-trip on ModelInputs with T, Option<T>, Vec<T>, Option<Vec<T>>.
    let parsed_defaults = ChoiceDemoInputs::from_wire_value(json!({
        "required_mode": "generate_new"
    }))
    .expect("required field + all defaults parse");
    let wire_back = parsed_defaults
        .to_wire_value()
        .expect("to_wire_value succeeds");
    assert_eq!(wire_back["required_mode"], json!("generate_new"));
    assert_eq!(wire_back["default_mode"], json!("original"));
    assert_eq!(wire_back["merged_extra_mode"], json!("original"));
    assert_eq!(wire_back["str_default_mode"], json!("2160p"));
    assert_eq!(wire_back["variant_default_mode"], json!("generate_new"));
    assert!(wire_back.get("opt_mode").is_none());
    assert!(wire_back.get("opt_none_mode").is_none());
    assert_eq!(wire_back["modes"], json!([]));
    assert!(wire_back.get("opt_modes").is_none());
    assert_eq!(wire_back["quality"], json!("standard"));

    let defaults_roundtrip = ChoiceDemoInputs::from_wire_value(wire_back)
        .expect("defaults wire round-trip succeeds");
    assert_eq!(defaults_roundtrip, parsed_defaults);

    let ChoiceDemoInputsFields {
        required_mode,
        default_mode,
        merged_extra_mode,
        str_default_mode,
        variant_default_mode,
        opt_mode,
        opt_none_mode,
        modes,
        opt_modes,
        quality,
    } = parsed_defaults.into_fields();
    assert_eq!(required_mode, AudioModeChoice::GenerateNew);
    assert_eq!(default_mode, AudioModeChoice::Original);
    assert_eq!(merged_extra_mode, AudioModeChoice::Original);
    assert_eq!(str_default_mode, AudioModeChoice::Uhd4k);
    assert_eq!(variant_default_mode, AudioModeChoice::GenerateNew);
    assert_eq!(opt_mode, None);
    assert_eq!(opt_none_mode, None);
    assert!(modes.is_empty());
    assert_eq!(opt_modes, None);
    assert_eq!(quality, PlainQualityChoice::Standard);

    // Explicit Option<T>, Vec<T>, and Option<Vec<T>> values round-trip identically.
    let parsed_full = ChoiceDemoInputs::from_wire_value(json!({
        "required_mode": "2160p",
        "opt_mode": "mute",
        "opt_none_mode": null,
        "modes": ["original", "2160p"],
        "opt_modes": ["generate_new", "mute"],
        "quality": "full"
    }))
    .expect("full choice payload parses");
    assert_eq!(parsed_full.required_mode, AudioModeChoice::Uhd4k);
    assert_eq!(parsed_full.opt_mode, Some(AudioModeChoice::Mute));
    assert_eq!(parsed_full.opt_none_mode, None);
    assert_eq!(
        parsed_full.modes,
        vec![AudioModeChoice::Original, AudioModeChoice::Uhd4k]
    );
    assert_eq!(
        parsed_full.opt_modes,
        Some(vec![AudioModeChoice::GenerateNew, AudioModeChoice::Mute])
    );
    assert_eq!(parsed_full.quality, PlainQualityChoice::Full);
    let roundtrip = ChoiceDemoInputs::from_wire_value(parsed_full.to_wire_value().unwrap())
        .expect("wire round-trip succeeds");
    assert_eq!(roundtrip, parsed_full);

    // 3. Invalid choice rejection (scalar, Option<T>, Vec<T>), wrong JSON type, and max_items.
    assert_eq!(
        ChoiceDemoInputs::from_wire_value(json!({ "required_mode": "unknown" })).unwrap_err(),
        SchemaError::InvalidChoiceStr {
            field: "required_mode".into(),
            value: "unknown".into(),
            choices: AudioModeChoice::CHOICES,
        }
    );
    assert_eq!(
        ChoiceDemoInputs::from_wire_value(json!({
            "required_mode": "original",
            "opt_mode": "nope"
        }))
        .unwrap_err(),
        SchemaError::InvalidChoiceStr {
            field: "opt_mode".into(),
            value: "nope".into(),
            choices: AudioModeChoice::CHOICES,
        }
    );
    assert_eq!(
        ChoiceDemoInputs::from_wire_value(json!({
            "required_mode": "original",
            "modes": ["original", "bad_item"]
        }))
        .unwrap_err(),
        SchemaError::InvalidChoiceStr {
            field: "modes[1]".into(),
            value: "bad_item".into(),
            choices: AudioModeChoice::CHOICES,
        }
    );
    assert!(matches!(
        ChoiceDemoInputs::from_wire_value(json!({ "required_mode": 42 })).unwrap_err(),
        SchemaError::InvalidType { ref field, .. } if field == "required_mode"
    ));
    assert_eq!(
        ChoiceDemoInputs::from_wire_value(json!({
            "required_mode": "original",
            "modes": ["original", "mute", "2160p", "generate_new"]
        }))
        .unwrap_err(),
        SchemaError::TooManyItems {
            field: "modes".into(),
            count: 4,
            max_items: 3,
        }
    );

    // 4. Static InputFieldSpec metadata & cozy.package/1 wire parity against legacy String choices.
    let default_field = ChoiceDemoInputs::FIELDS
        .iter()
        .find(|f| f.name == "default_mode")
        .unwrap();
    assert_eq!(default_field.ty, FieldType::String);
    assert_eq!(default_field.default, Some(DefaultValue::Str("original")));
    assert_eq!(
        default_field.constraints,
        &[FieldConstraint::ChoicesStr(AudioModeChoice::CHOICES)]
    );

    let variant_field = ChoiceDemoInputs::FIELDS
        .iter()
        .find(|f| f.name == "variant_default_mode")
        .unwrap();
    assert_eq!(
        variant_field.default,
        Some(DefaultValue::Str("generate_new"))
    );

    const PARITY_EPS: &[cozy_plugin_spec::EntrypointSpec] = &[
        entrypoint_spec::<LegacyStringChoiceInputs>(OutputKind::Text),
        entrypoint_spec::<TypedChoiceParityInputs>(OutputKind::Text),
        entrypoint_spec::<ChoiceDemoInputs>(OutputKind::Text),
    ];
    const PARITY_SPEC: ModelSpec = ModelSpec {
        id: "_/choice-parity",
        aliases: &[],
        title: "Choice Parity",
        summary: "Verify cozy.package/1 parity between String choices and ModelChoice enums",
        runtime: RuntimeKind::Strassen,
        family: "choice-parity",
        application: "choice_parity:app",
        entrypoints: PARITY_EPS,
        slots: &[],
        parallel_degrees: &[1],
        canvas: None,
        prompting: PromptingSpec::NONE,
        prompt_guide: None,
        recipes: &[],
        retired_fields: &[],
        capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
    };

    let manifest = PARITY_SPEC.to_package_manifest_json();
    let funcs = manifest["functions"].as_array().unwrap();
    let legacy_fields = &funcs[0]["request"]["fields"];
    let typed_fields = &funcs[1]["request"]["fields"];
    assert_eq!(
        legacy_fields, typed_fields,
        "ModelChoice fields must emit byte-identical cozy.package/1 request.fields JSON to String + choices(...)"
    );

    // Verify `extra.options` metadata emitted from `#[cozy(label = "...", description = "...")]`.
    let demo_fields = funcs[2]["request"]["fields"].as_array().unwrap();
    let default_mode_json = demo_fields
        .iter()
        .find(|f| f["name"] == "default_mode")
        .unwrap();
    assert_eq!(
        default_mode_json["type"],
        json!({ "literal": ["original", "generate_new", "2160p", "mute"] })
    );
    assert_eq!(default_mode_json["default"], json!("original"));
    assert_eq!(
        default_mode_json["extra"]["options"],
        json!({
            "original": {
                "words": "Keep Original",
                "description": "Preserve source audio track"
            },
            "generate_new": {
                "words": "Generate Audio"
            },
            "2160p": {
                "words": "4K Audio Preset"
            }
        })
    );

    // Verify deep-merge between `ModelChoice::OPTION_META` and field `extra_json`:
    // disjoint key (`label`) preserved, conflicting subkey (`original.words`) overridden,
    // non-conflicting subkey (`original.description`) and sibling variants preserved, and
    // new variant (`mute`) merged cleanly.
    let merged_mode_json = demo_fields
        .iter()
        .find(|f| f["name"] == "merged_extra_mode")
        .unwrap();
    assert_eq!(merged_mode_json["extra"]["label"], json!("Audio"));
    assert_eq!(
        merged_mode_json["extra"]["options"],
        json!({
            "original": {
                "words": "Source Audio",
                "description": "Preserve source audio track"
            },
            "generate_new": {
                "words": "Generate Audio"
            },
            "2160p": {
                "words": "4K Audio Preset"
            },
            "mute": {
                "words": "Silent"
            }
        })
    );

    // Verify `Vec<T>` and `Option<Vec<T>>` emit list-of-literal wire types.
    let modes_json = demo_fields.iter().find(|f| f["name"] == "modes").unwrap();
    assert_eq!(
        modes_json["type"],
        json!({ "list": { "literal": ["original", "generate_new", "2160p", "mute"] } })
    );
    let opt_modes_json = demo_fields
        .iter()
        .find(|f| f["name"] == "opt_modes")
        .unwrap();
    assert_eq!(
        opt_modes_json["type"],
        json!({
            "union": [
                "null",
                { "list": { "literal": ["original", "generate_new", "2160p", "mute"] } }
            ]
        })
    );
}
