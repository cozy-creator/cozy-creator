//! Static metadata for built-in Strassen and native LLM packages.
//!
//! The generated registry compiles model-owned declarations and the remaining central specs
//! without linking model execution code. All consumers project manifests from [`CATALOG`].

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod shared;
#[path = "targets.gen.rs"]
pub mod targets;

pub use cozy_plugin_spec::{ModelSpec, RuntimeKind};

// Fail at compile time, including in clients which never construct a GPU worker.
const fn checked(spec: ModelSpec) -> ModelSpec {
    assert!(!spec.parallel_degrees.is_empty(), "missing parallel degree");
    let mut i = 0;
    while i < spec.parallel_degrees.len() {
        assert!(spec.parallel_degrees[i] > 0, "invalid parallel degree");
        i += 1;
    }
    if let Some(c) = spec.canvas {
        assert!(c.grid > 0 && c.min_side > 0 && c.min_side <= c.max_side, "invalid canvas bounds");
        assert!(0.0 < c.default_mp && c.default_mp <= c.max_mp && c.max_mp.is_finite(), "invalid megapixels");
    }
    spec
}

// Existing clients see the same entrypoint order even when the conversion is authored separately.
const fn with_conversion<const N: usize>(
    entries: &[cozy_plugin_spec::EntrypointSpec],
    position: usize,
    conversion: cozy_plugin_spec::EntrypointSpec,
) -> [cozy_plugin_spec::EntrypointSpec; N] {
    assert!(N == entries.len() + 1 && position < N);
    let mut result = [conversion; N];
    let mut i = 0;
    while i < entries.len() {
        result[if i < position { i } else { i + 1 }] = entries[i];
        i += 1;
    }
    result
}

pub mod models;
pub use models::CATALOG;

/// Alias for [`CATALOG`] containing every built-in [`ModelSpec`].
pub const ALL_SPECS: &[&ModelSpec] = CATALOG;

/// Look up a built-in [`ModelSpec`] by canonical package id (`_/flux-2`), short name (`flux-2`),
/// versioned ref (`_/flux-2@0.13.2`), or alias (`flux-3-klein`, `seedvr2-7b`).
pub fn find_spec(id_or_alias: &str) -> Option<&'static ModelSpec> {
    CATALOG
        .iter()
        .copied()
        .find(|spec| spec.matches_id(id_or_alias))
}

/// Look up a built-in [`ModelSpec`] by its executor application entrypoint (`flux_2:app`, `h3:app`).
pub fn find_spec_by_application(application: &str) -> Option<&'static ModelSpec> {
    let trimmed = application.trim();
    if !trimmed.contains(':') {
        return None;
    }
    CATALOG
        .iter()
        .copied()
        .find(|spec| spec.application.eq_ignore_ascii_case(trimmed))
}

/// All built-in Strassen diffusion / video / vision models (`RuntimeKind::Strassen`).
pub fn strassen_specs() -> impl Iterator<Item = &'static ModelSpec> {
    CATALOG
        .iter()
        .copied()
        .filter(|spec| spec.runtime == RuntimeKind::Strassen)
}

/// All built-in native LLM / VLM models (`RuntimeKind::NativeLlm`).
pub fn llm_specs() -> impl Iterator<Item = &'static ModelSpec> {
    CATALOG
        .iter()
        .copied()
        .filter(|spec| spec.runtime == RuntimeKind::NativeLlm)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use cozy_plugin_spec::{ModelInputs, PACKAGE_FORMAT, SchemaError};
    use serde_json::json;

    use super::*;

    #[test]
    fn catalog_contains_all_14_unique_builtin_models() {
        assert_eq!(CATALOG.len(), 14);
        assert_eq!(ALL_SPECS.len(), 14);
        assert_eq!(strassen_specs().count(), 11);
        assert_eq!(llm_specs().count(), 3);

        let mut ids = HashSet::new();
        let mut apps = HashSet::new();
        for spec in CATALOG {
            assert!(ids.insert(spec.id), "duplicate model id {}", spec.id);
            assert!(
                apps.insert(spec.application),
                "duplicate application {}",
                spec.application
            );
            assert!(!spec.title.is_empty(), "{} missing title", spec.id);
            assert!(!spec.summary.is_empty(), "{} missing summary", spec.id);
            assert!(!spec.family.is_empty(), "{} missing family", spec.id);
            assert!(
                !spec.entrypoints.is_empty(),
                "{} must declare entrypoints",
                spec.id
            );

            // Emit canonical cozy.package/1 JSON with zero legacy keys.
            let doc = spec.to_package_manifest_json();
            let obj = doc.as_object().expect("manifest must be JSON object");
            assert_eq!(doc["format"], PACKAGE_FORMAT);
            assert_eq!(doc["package"], spec.canonical_package_name());
            assert_eq!(doc["family"], spec.family_name());
            assert!(!obj.contains_key("entrypoints"));
            assert!(!obj.contains_key("application"));
            assert!(!obj.contains_key("schema"));

            let funcs = doc["functions"].as_array().expect("functions array");
            assert_eq!(funcs.len(), spec.entrypoints.len());
            for func in funcs {
                assert!(
                    func.get("invocable").is_none(),
                    "{}/{} must not emit legacy `invocable` block",
                    spec.id,
                    func["name"]
                );
            }
        }
    }

    #[test]
    fn typed_declarations_reject_invalid_limits() {
        let base = models::flux_3_klein::SPEC;
        for degrees in [&[][..], &[1, 0][..]] {
            assert!(std::panic::catch_unwind(|| checked(ModelSpec { parallel_degrees: degrees, ..base })).is_err());
        }
        let c = base.canvas.unwrap();
        for bad in [
            cozy_plugin_spec::CanvasPolicy { grid: 0, ..c },
            cozy_plugin_spec::CanvasPolicy { min_side: c.max_side + 1, ..c },
            cozy_plugin_spec::CanvasPolicy { max_mp: f64::NAN, ..c },
            cozy_plugin_spec::CanvasPolicy { default_mp: c.max_mp + 1.0, ..c },
        ] {
            assert!(std::panic::catch_unwind(|| checked(ModelSpec { canvas: Some(bad), ..base })).is_err());
        }
    }

    #[test]
    fn every_lookup_has_a_single_owner_including_aliases() {
        for spec in CATALOG {
            for key in std::iter::once(&spec.id).chain(spec.aliases) {
                let owners: Vec<_> = CATALOG
                    .iter()
                    .filter(|candidate| candidate.matches_id(key))
                    .map(|candidate| candidate.id)
                    .collect();
                assert_eq!(owners, [spec.id], "ambiguous model key {key}");
            }
            assert_eq!(
                find_spec_by_application(spec.application).map(|owner| owner.id),
                Some(spec.id),
                "ambiguous application {}",
                spec.application
            );
        }
    }

    #[test]
    fn klein_preserves_typed_inputs_and_component_specific_recipes() {
        let spec = &models::flux_3_klein::SPEC;
        let input = models::flux_3_klein::ImageInput::from_wire_value(json!({
            "prompt": "A willow tree beside a canal"
        }))
        .unwrap();
        assert_eq!(input.megapixels, 4);
        assert!(input.turbo);
        assert_eq!(spec.id, "_/flux.3-klein");
        assert_eq!(spec.entrypoints[3].name, "quantize");
        assert_eq!(spec.parallel_degrees, [1]);
        let canvas = spec.canvas.unwrap();
        assert_eq!(
            (canvas.grid, canvas.min_side, canvas.max_side),
            (16, 64, 4096)
        );
        assert_eq!((canvas.max_mp, canvas.default_mp), (4.0, 4.0));
        let recipe = spec.recipes.iter().find(|r| r.name == "nvfp4").unwrap();
        assert_eq!(recipe.plan.components, ["transformer", "text_encoder"]);
        assert_eq!(recipe.plan.encoding, "int8.convrot");
        assert_eq!(
            recipe.plan.encodings,
            [
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*blocks.*", "nvfp4"),
            ]
        );
    }

    #[test]
    fn find_spec_resolves_canonical_short_versioned_and_aliases() {
        assert_eq!(
            find_spec("flux-3-klein").map(|s| s.id),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find_spec("_/flux.3-klein@0.13.2").map(|s| s.id),
            Some("_/flux.3-klein")
        );
        assert_eq!(find_spec("qwen-4").map(|s| s.id), Some("_/qwen4"));
        assert_eq!(
            find_spec_by_application("h3:app").map(|s| s.id),
            Some("_/minimax-h3")
        );
        assert_eq!(
            find_spec_by_application("qwen4:app").map(|s| s.id),
            Some("_/qwen4")
        );
        assert!(find_spec("nonexistent-model").is_none());
    }

    #[test]
    fn typed_model_inputs_roundtrip_and_strict_validation() {
        let klein_img = models::flux_3_klein::ImageInput::from_wire_value(json!({
            "prompt": "A serene alpine lake at sunrise",
            "megapixels": 4
        }))
        .expect("flux.3-klein image input parses");
        assert!(klein_img.turbo);
        assert_eq!(klein_img.megapixels, 4);
        assert_eq!(klein_img.prompt.text, "A serene alpine lake at sunrise");

        let retired_instr = models::flux_3_klein::ImageInput::from_wire_value(json!({
            "instructions": "A serene alpine lake at sunrise"
        }))
        .unwrap_err();
        assert!(
            matches!(retired_instr, SchemaError::RetiredField { ref field, .. } if field == "instructions"),
            "expected RetiredField for instructions, got {retired_instr:?}"
        );

        let bad_mp = models::flux_3_klein::ImageInput::from_wire_value(json!({
            "megapixels": 99
        }))
        .unwrap_err();
        assert!(matches!(bad_mp, SchemaError::InvalidChoiceI64 { .. }));

        let unknown = models::birefnet::RemoveBackgroundInput::from_wire_value(json!({
            "image": "sha256:abc123",
            "bogus": true
        }))
        .unwrap_err();
        assert!(matches!(unknown, SchemaError::UnknownField { .. }));

        // Retired field check at spec and typed-input levels
        let err = models::qwen_image_2::SPEC
            .check_retired_field(Some("generate"), "keep_unchanged")
            .unwrap_err();
        assert!(matches!(err, SchemaError::RetiredField { .. }));

        let transparent_spec_err = models::qwen_image_2::SPEC
            .check_retired_field(Some("generate"), "transparent")
            .unwrap_err();
        assert!(matches!(
            transparent_spec_err,
            SchemaError::RetiredField { ref field, ref reason, .. }
                if field == "transparent" && reason.contains("birefnet")
        ));
        for err in [
            models::qwen_image_2::GenerateInput::from_wire_value(json!({
                "prompt": "glass orb",
                "transparent": true
            }))
            .unwrap_err(),
            models::qwen_image_2::GenerateTurboInput::from_wire_value(json!({
                "prompt": "glass orb",
                "transparent": true
            }))
            .unwrap_err(),
            models::qwen_image_2::ImageInput::from_wire_value(json!({
                "prompt": "glass orb",
                "transparent": true
            }))
            .unwrap_err(),
        ] {
            assert!(
                matches!(
                    err,
                    SchemaError::RetiredField { ref field, ref reason, .. }
                        if field == "transparent" && reason.contains("birefnet")
                ),
                "qwen-image-2 must loudly reject retired `transparent`: {err:?}"
            );
        }
    }

    #[test]
    fn generated_targets_module_matches_all_specs() {
        let total_entrypoints: usize = ALL_SPECS.iter().map(|s| s.entrypoints.len()).sum();
        assert_eq!(targets::ALL_TARGETS.len(), total_entrypoints);
        assert_eq!(targets::ALL_TARGET_SPECS.len(), total_entrypoints);

        assert_eq!(targets::flux_3_klein::IMAGE, "flux.3-klein/image");
        assert_eq!(targets::qwen_image_2::IMAGE, "qwen-image-2/image");
        assert_eq!(targets::qwen4::ASK, "qwen4/ask");
        assert_eq!(
            targets::seedvr2::UPSCALE_IMAGE,
            "seedvr2/upscale_image"
        );
        assert!(targets::is_known_target(
            targets::seedvr2::UPSCALE_IMAGE
        ));
        assert!(!targets::is_known_target("seedvr/upscale"));
        assert!(targets::find_target("flux.3-klein/image").is_some());
    }

    #[test]
    fn minimax_h3_image_pe_and_qwen_image_2_enhancer_match_upstream_specs() {
        use cozy_plugin_spec::{NativeSystemPrompt, NativeUserFormat};

        // Live RTX 4090 qualification (`kyouko`, 2026-12-23): temperature 0.6 + max_tokens 6144
        // with thinking enabled avoids empty post-`</think>` completions seen at temperature 1.0.
        let mm = models::minimax_h3_image::SPEC.prompting.native_rewriter.expect("minimax native_rewriter");
        assert_eq!(
            (mm.top_k, mm.temperature, mm.max_tokens, mm.top_p, mm.thinking),
            (Some(20), 0.6, 6144, Some(0.95), Some(true))
        );
        assert_eq!(mm.stop, &["<|im_end|>", "<|endoftext|>"]);
        // Empty static system delegates verbatim author prompts (`prompt/t2i/*`, `prompt/edit/*`)
        // to the `minimaxai/minimax-h3-image-pe` checkpoint in the LLM runtime (zero paraphrases).
        assert_eq!(mm.system_t2i, NativeSystemPrompt::Static(""));
        assert_eq!(mm.system_i2i, NativeSystemPrompt::Static(""));
        assert_eq!(mm.user_t2i, NativeUserFormat::PlainDraft);
        assert!(matches!(mm.user_i2i, NativeUserFormat::OptionalAspectPrefix { .. }));

        // Live RTX 4090 qualification (`kyouko`, 2026-12-23): thinking disabled + temperature 0.4 +
        // 2048 token budget prevents 93s endless reasoning loops and emits valid JSON in ~10.8s.
        let qwen2 = models::qwen_image_2::SPEC
            .prompting
            .native_rewriter
            .expect("qwen-image-2 native_rewriter");
        assert_eq!(
            (
                qwen2.temperature,
                qwen2.max_tokens,
                qwen2.edit_max_tokens,
                qwen2.thinking
            ),
            (0.4, 2048, Some(2048), Some(false))
        );

        let doc = models::minimax_h3_image::SPEC.to_package_manifest_json();
        let nr = &doc["prompting"]["default"]["default"]["native_rewriter"];
        assert_eq!(nr["top_k"], json!(20));
    }

    /// Owner decision (2026-12-20): `prompt` is the single canonical field across all prompt-bearing
    /// catalog models; `instructions` is hard-cut and must fail loudly with `SchemaError::RetiredField`.
    #[test]
    fn prompt_is_canonical_and_instructions_fails_loudly_with_retired_field() {
        let mh3 = models::minimax_h3_image::GenerateInput::from_wire_value(json!({
            "prompt": "a red fox"
        }))
        .expect("minimax-h3-image/generate accepts canonical `prompt`");
        assert_eq!(mh3.prompt.text, "a red fox");
        assert!(matches!(
            models::minimax_h3_image::GenerateInput::from_wire_value(json!({
                "instructions": "a red fox"
            })),
            Err(SchemaError::RetiredField { ref field, .. }) if field == "instructions"
        ));

        let ph3 = models::p_h3_image::GenerateInput::from_wire_value(json!({
            "prompt": "a red fox"
        }))
        .expect("p-h3-image/generate accepts canonical `prompt`");
        assert_eq!(ph3.prompt.text, "a red fox");
        assert!(matches!(
            models::p_h3_image::GenerateInput::from_wire_value(json!({
                "instructions": "a red fox"
            })),
            Err(SchemaError::RetiredField { ref field, .. }) if field == "instructions"
        ));

        let orbit_err = models::orbit::OrbitInput::from_wire_value(json!({
            "instructions": "spin around <hero>"
        }))
        .unwrap_err();
        assert!(matches!(orbit_err, SchemaError::RetiredField { ref field, .. } if field == "instructions"));

        let qwen_write_err = models::qwen3::WriteInput::from_wire_value(json!({
            "instructions": "summarize"
        }))
        .unwrap_err();
        assert!(matches!(qwen_write_err, SchemaError::RetiredField { ref field, .. } if field == "instructions"));

        // Owner decision (2026-12-20): MiniMax-H3 collapses multi-beat (`summary`/`beats`/`soundscape`/`music`)
        // into a single `prompt` + `duration_s` (with `duration` alias); all 5 retired keys fail loudly.
        let h3_gen = models::minimax_h3::GenerateInput::from_wire_value(json!({
            "prompt": "[summary]\nA red fox runs across fresh snow."
        }))
        .expect("minimax-h3/generate accepts single `prompt` with default duration_s");
        assert_eq!(h3_gen.prompt.text, "[summary]\nA red fox runs across fresh snow.");
        assert_eq!(h3_gen.duration_s, 5.0);
        assert!(!h3_gen.hear_source_audio);
        assert!(h3_gen.generate_audio);
        assert_eq!(h3_gen.quality, models::minimax_h3::H3Quality::Standard);

        let h3_gen_alias = models::minimax_h3::GenerateInput::from_wire_value(json!({
            "prompt": "A red fox runs across fresh snow.",
            "duration": 12
        }))
        .expect("minimax-h3/generate accepts `duration` alias for `duration_s`");
        assert_eq!(h3_gen_alias.duration_s, 12.0);

        let h3_edit_default = models::minimax_h3::EditInput::from_wire_value(json!({
            "plate": "sha256:plate0",
            "prompt": "Turn daylight into moody twilight rain."
        }))
        .expect("minimax-h3/edit accepts single `prompt` and omits duration_s by default");
        assert_eq!(h3_edit_default.prompt.text, "Turn daylight into moody twilight rain.");
        assert_eq!(h3_edit_default.duration_s, None);
        assert!(h3_edit_default.hear_source_audio);
        assert!(!h3_edit_default.generate_audio);
        assert_eq!(h3_edit_default.edit, models::minimax_h3::H3EditMode::VfxEdit);
        assert_eq!(h3_edit_default.quality, models::minimax_h3::H3Quality::Standard);
        assert_eq!(h3_edit_default.composite, models::minimax_h3::VideoCompositeMode::Off);

        for (raw, expected) in [
            ("off", models::minimax_h3::VideoCompositeMode::Off),
            ("auto", models::minimax_h3::VideoCompositeMode::Auto),
            ("on", models::minimax_h3::VideoCompositeMode::On),
        ] {
            let parsed = models::minimax_h3::EditInput::from_wire_value(json!({
                "plate": "sha256:plate0",
                "prompt": "Swap the jacket to leather.",
                "composite": raw
            }))
            .expect("minimax-h3/edit accepts valid composite mode");
            assert_eq!(parsed.composite, expected);
        }
        assert!(
            models::minimax_h3::EditInput::from_wire_value(json!({
                "plate": "sha256:plate0",
                "prompt": "Swap the jacket to leather.",
                "composite": "invalid_mode"
            }))
            .is_err()
        );

        let h3_edit_alias = models::minimax_h3::EditInput::from_wire_value(json!({
            "plate": "sha256:plate0",
            "prompt": "Turn daylight into moody twilight rain.",
            "duration": 9.0
        }))
        .expect("minimax-h3/edit accepts `duration` alias for `duration_s`");
        assert_eq!(h3_edit_alias.duration_s, Some(9.0));

        for retired in ["instructions", "summary", "beats", "soundscape", "music"] {
            let gen_err = models::minimax_h3::GenerateInput::from_wire_value(json!({
                retired: "legacy"
            }))
            .unwrap_err();
            assert!(
                matches!(gen_err, SchemaError::RetiredField { ref field, .. } if field == retired),
                "minimax-h3/generate must fail loudly with RetiredField for `{retired}`, got {gen_err:?}"
            );

            let edit_err = models::minimax_h3::EditInput::from_wire_value(json!({
                "plate": "sha256:plate0",
                retired: "legacy"
            }))
            .unwrap_err();
            assert!(
                matches!(edit_err, SchemaError::RetiredField { ref field, .. } if field == retired),
                "minimax-h3/edit must fail loudly with RetiredField for `{retired}`, got {edit_err:?}"
            );

            let spec_err = models::minimax_h3::SPEC
                .check_retired_field(None, retired)
                .unwrap_err();
            assert!(
                matches!(spec_err, SchemaError::RetiredField { ref field, .. } if field == retired),
                "minimax-h3 SPEC must fail loudly with RetiredField for `{retired}`, got {spec_err:?}"
            );
        }

        let prompt_models = [
            &models::flux_3_klein::SPEC,
            &models::minimax_h3::SPEC,
            &models::minimax_h3_image::SPEC,
            &models::orbit::SPEC,
            &models::p_h3_image::SPEC,
            &models::prompt_enhancer::SPEC,
            &models::qwen3::SPEC,
            &models::qwen3_5::SPEC,
            &models::qwen4::SPEC,
            &models::qwen_image_2::SPEC,
        ];
        for spec in prompt_models {
            let err = spec
                .check_retired_field(None, "instructions")
                .expect_err("instructions must be retired on every prompt-bearing model");
            assert!(
                matches!(err, SchemaError::RetiredField { ref field, .. } if field == "instructions"),
                "{} must retire `instructions`, got {err:?}",
                spec.id
            );

            let doc = spec.to_package_manifest_json();
            assert!(
                doc["retired_fields"].get("instructions").is_some(),
                "{} manifest must declare retired_fields.instructions",
                spec.id
            );
            for func in doc["functions"].as_array().expect("functions array") {
                for field in func["request"]["fields"].as_array().expect("request fields") {
                    assert_ne!(
                        field["name"],
                        json!("instructions"),
                        "{}/{} must not declare `instructions`",
                        spec.id,
                        func["name"]
                    );
                    if let Some(aliases) = field.get("extra").and_then(|e| e.get("aliases")).and_then(|a| a.as_array()) {
                        assert!(
                            !aliases.iter().any(|a| a == "instructions" || a == "prompt"),
                            "{}/{}.{} must not alias `instructions` or `prompt`: {aliases:?}",
                            spec.id,
                            func["name"],
                            field["name"]
                        );
                    }
                }
            }
        }
    }

    /// One request vocabulary (xs-282): no field takes a Diffusers word as an alias.
    #[test]
    fn requests_take_no_diffusers_aliases() {
        const DIFFUSERS: [&str; 5] = ["num_inference_steps", "guidance_scale", "init_image", "mask_image", "inpaint_mask"];
        for spec in CATALOG {
            for ep in spec.entrypoints {
                for field in ep.fields {
                    for alias in field.aliases {
                        assert!(!DIFFUSERS.contains(alias), "{}/{}.{} aliases Diffusers' `{alias}`", spec.id, ep.name, field.name);
                    }
                }
            }
        }
        for key in DIFFUSERS {
            assert!(
                matches!(models::flux_3_klein::GenerateInput::from_wire_value(json!({ (key): 1 })), Err(SchemaError::UnknownField { .. })),
                "flux.3-klein/generate must refuse `{key}`"
            );
        }
    }

    /// One request vocabulary (xs-282): no field is named by a Diffusers word.
    #[test]
    fn no_field_is_named_by_a_diffusers_word() {
        const DIFFUSERS: [&str; 5] = ["num_inference_steps", "guidance_scale", "init_image", "mask_image", "inpaint_mask"];
        for spec in CATALOG {
            for ep in spec.entrypoints {
                for field in ep.fields {
                    assert!(!DIFFUSERS.contains(&field.name), "{}/{} declares Diffusers' `{}`", spec.id, ep.name, field.name);
                }
            }
        }
    }

    #[test]
    fn prompt_guide_markdown_is_exported_in_package_manifests_for_core_models() {
        let required: &[(&str, &[&str])] = &[
            ("_/flux.3-klein", &["image 1", "image 2", "canvas_expansion", "selected_slots", "character references"]),
            ("_/qwen-image-2", &["<image1>", "<image2>", "canvas_expansion", "selected_slots", "character references"]),
            ("_/minimax-h3", &["subject_definitions:", "retention_analysis:", "selected_slots", "character references"]),
            ("_/minimax-h3-image", &["<Picture 1>", "<Subject 1>", "role: \"edit\"", "canvas_expansion", "selected_slots", "character references"]),
            ("_/p-h3-image", &["Edit <Picture 1>.", "<Picture 2>", "canvas_expansion", "selected_slots", "character references"]),
        ];
        for &(id, expected_tokens) in required {
            let spec = find_spec(id).unwrap_or_else(|| panic!("missing catalog spec for {id}"));
            let guide = spec
                .prompt_guide
                .unwrap_or_else(|| panic!("{id} must export prompt_guide from PROMPT_GUIDE*.md"));
            assert!(!guide.trim().is_empty(), "{id} prompt_guide must be non-empty");
            assert!(
                !guide.to_ascii_lowercase().contains("character plate"),
                "{id} prompt_guide must use 'character references'/'reference pictures', never 'character plate'"
            );
            let manifest = spec.to_package_manifest_json();
            let emitted = manifest
                .get("prompt_guide")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| panic!("{id} cozy.package/1 manifest missing `prompt_guide`"));
            assert_eq!(emitted, guide.trim());
            for token in expected_tokens {
                assert!(
                    emitted.contains(token),
                    "{id} prompt_guide missing required token {token:?}"
                );
            }
        }
    }

    #[test]
    fn minimax_h3_image_prompt_guide_keeps_picture_1_as_edit_base_not_subject_1() {
        let guide = find_spec("_/minimax-h3-image")
            .and_then(|s| s.prompt_guide)
            .expect("minimax-h3-image prompt_guide");
        assert!(
            !guide.contains("bind `<Picture 1>` first as `<Subject 1>`"),
            "PROMPT_GUIDE_IMAGE.md must never instruct binding <Picture 1> as <Subject 1> on edit"
        );
        assert!(
            !guide.to_ascii_lowercase().contains("character plate"),
            "PROMPT_GUIDE_IMAGE.md must use 'character references' / 'reference pictures' wording"
        );
        assert!(
            guide.contains("NEVER assign `<Subject 1>` to `<Picture 1>`"),
            "PROMPT_GUIDE_IMAGE.md must explicitly forbid assigning <Subject 1> to <Picture 1> when role is edit"
        );
        assert!(
            guide.contains("The person shown in <Picture 2> and <Picture 3> is <Subject 1>."),
            "PROMPT_GUIDE_IMAGE.md must start reference-picture subject numbering at <Subject 1>"
        );
        assert!(
            guide.contains("The target image edits <Picture 1> so that"),
            "PROMPT_GUIDE_IMAGE.md Stage 2 must reference <Picture 1> directly as the base image being edited"
        );
    }

    /// Re-noising an existing picture or latent is `denoise`; `strength` is a LoRA's weight (xs-282). Where `strength` was the
    /// field, it is retired, so an old request is refused, never dropped.
    #[test]
    fn renoise_is_denoise_never_strength() {
        for spec in CATALOG {
            for ep in spec.entrypoints {
                for field in ep.fields {
                    assert!(!field.aliases.iter().any(|alias| matches!(*alias, "strength" | "denoise")), "{}/{}.{}", spec.id, ep.name, field.name);
                }
            }
        }
        let renamed = [
            (&models::minimax_h3::SPEC, "regenerate_shot"),
            (&models::minimax_h3::SPEC, "upscale"),
        ];
        for (spec, function) in renamed {
            let fields = spec.entrypoint(function).expect("entrypoint").fields;
            assert!(fields.iter().any(|f| f.name == "denoise") && fields.iter().all(|f| f.name != "strength"), "{}/{function}", spec.id);
            assert!(matches!(spec.check_retired_field(Some(function), "strength"), Err(SchemaError::RetiredField { .. })), "{}/{function}", spec.id);
        }
    }

    #[test]
    fn family_slugs_align_with_tensorfs_families_and_recipes_omit_python_modules() {
        use std::collections::BTreeSet;
        use std::path::Path;

        // Every built-in recipe must omit dead Python `module` strings in `cozy.package/1` JSON.
        let mut total_recipes = 0usize;
        for spec in CATALOG {
            total_recipes += spec.recipes.len();
            let doc = spec.to_package_manifest_json();
            if let Some(recipes) = doc.get("recipes").and_then(|v| v.as_array()) {
                for recipe in recipes {
                    assert!(
                        recipe.get("module").is_none(),
                        "{} recipe {} must not emit dead Python `module` field",
                        spec.id,
                        recipe["name"]
                    );
                }
            }
        }
        assert!(total_recipes >= 20, "expected active catalog recipe coverage, got {total_recipes}");

        // Bidirectional check on all 5 historical spelling pairs.
        for &(catalog_slug, tfs_slug) in shared::FAMILY_SLUG_ALIASES {
            assert_eq!(shared::canonical_tensorfs_family(catalog_slug), tfs_slug);
            assert_eq!(shared::canonical_catalog_family(tfs_slug), catalog_slug);
            assert!(shared::same_family_slug(catalog_slug, tfs_slug));
            assert!(shared::same_family_slug(tfs_slug, catalog_slug));
        }

        // Cross-check every `crates/tensorfs-tools/families/*.json` file against CATALOG families.
        let catalog_families: BTreeSet<&str> = CATALOG.iter().map(|spec| spec.family).collect();
        let families_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../tensorfs-tools/families");
        let mut checked_tfs_families = 0usize;
        for entry in std::fs::read_dir(&families_dir).expect("read tensorfs-tools/families") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let doc: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).expect("read family json"))
                    .expect("parse family json");
            let tfs_name = doc["name"].as_str().expect("family name string");
            checked_tfs_families += 1;
            let mapped = shared::canonical_catalog_family(tfs_name);
            assert!(
                catalog_families.contains(mapped),
                "tensorfs family {tfs_name:?} (mapped to {mapped:?}) has no matching catalog ModelSpec.family"
            );
            assert_eq!(
                shared::canonical_tensorfs_family(mapped),
                tfs_name,
                "family slug mapping must round-trip for {tfs_name:?}"
            );
        }
        assert_eq!(checked_tfs_families, 3);
    }

    #[test]
    fn every_builtin_quantize_entrypoint_is_ephemeral_and_exclusive() {
        use cozy_plugin_spec::ConcurrencyMode;

        let mut quantize_count = 0usize;
        for spec in ALL_SPECS {
            let Some(ep) = spec.entrypoint("quantize") else {
                continue;
            };
            quantize_count += 1;
            let caps = spec.entrypoint_capabilities(ep.name);
            assert!(
                caps.ephemeral_outputs,
                "{}/quantize MUST declare ephemeral_outputs == true (cl-1374)",
                spec.id
            );
            assert_eq!(
                caps.concurrency,
                ConcurrencyMode::Exclusive,
                "{}/quantize MUST declare concurrency == Exclusive",
                spec.id
            );

            let doc = spec.to_package_manifest_json();
            let q_fn = doc["functions"]
                .as_array()
                .expect("functions array")
                .iter()
                .find(|f| f["name"] == "quantize")
                .expect("quantize function in manifest");
            assert_eq!(
                q_fn["capabilities"]["ephemeral_outputs"],
                json!(true),
                "{}/quantize manifest JSON must emit ephemeral_outputs: true",
                spec.id
            );
            assert_eq!(
                q_fn["capabilities"]["concurrency"],
                json!("exclusive"),
                "{}/quantize manifest JSON must emit concurrency: exclusive",
                spec.id
            );
        }
        // Regression guard: ensure flagship specs with custom or inline quantize specs were checked.
        assert!(
            quantize_count >= 8,
            "expected at least 8 built-in quantize entrypoints, found {quantize_count}"
        );
        for flagship in ["_/qwen-image-2", "_/p-h3-image", "_/minimax-h3-image", "_/qwen4", "_/flux.3-klein", "_/seedvr2", "_/relayvsr"] {
            let spec = find_spec(flagship).expect("flagship spec");
            let caps = spec.entrypoint_capabilities("quantize");
            assert!(caps.ephemeral_outputs, "{flagship}/quantize must be ephemeral");
            assert_eq!(caps.concurrency, ConcurrencyMode::Exclusive, "{flagship}/quantize must be exclusive");
        }
    }

    #[test]
    fn minimax_h3_image_recipes_preserve_vae_decoder_and_expose_optional_vae_slot() {
        let spec = &models::minimax_h3_image::SPEC;
        let doc = spec.to_package_manifest_json();
        let emitted_recipes = doc["recipes"].as_array().expect("minimax-h3-image manifest recipes");
        for (lane, expected_fp) in [
            ("int8", "sha256:c7a5150efd168a3ea1878fe9babd4e1840e53842d860b9385f296eb635929e97"),
            ("nvfp4", "sha256:f7b433b0cb3fc9997563f13df6e7a0492a3fc125cf92055e116f13dc2a7cc645"),
        ] {
            let recipe = spec
                .recipes
                .iter()
                .find(|r| r.lane == lane)
                .unwrap_or_else(|| panic!("missing minimax-h3-image `{lane}` recipe"));
            assert_eq!(
                recipe.plan.components,
                &["transformer"],
                "minimax-h3-image `{lane}` recipe must not quantize `vae_decoder` (cr-666)"
            );
            assert!(
                recipe
                    .plan
                    .include
                    .iter()
                    .all(|pat| !pat.starts_with("vae_decoder.")),
                "minimax-h3-image `{lane}` recipe must exclude `vae_decoder.*` patterns"
            );
            assert_eq!(
                recipe.fingerprint, expected_fp,
                "minimax-h3-image `{lane}` recipe fingerprint must match updated canonical plan JSON"
            );
            let emitted = emitted_recipes
                .iter()
                .find(|r| r["lane"] == lane)
                .unwrap_or_else(|| panic!("missing emitted `{lane}` recipe"));
            assert_eq!(emitted["fingerprint"], expected_fp);
            assert_eq!(emitted["plan"]["components"], json!(["transformer"]));
            let canonical_plan = serde_json::to_string(&emitted["plan"]).unwrap();
            assert!(!canonical_plan.contains("vae_decoder"), "{lane} canonical plan leaked vae_decoder: {canonical_plan}");
        }

        let generate = spec.entrypoint("generate").expect("generate entrypoint");
        let slots = generate.slots.expect("minimax-h3-image/generate slots");
        let vae = slots
            .iter()
            .find(|s| s.name == "vae")
            .expect("minimax-h3-image/generate must expose optional companion `vae` slot");
        assert!(!vae.required, "companion `vae` slot must be optional");
        assert_eq!(vae.default_ref, None, "companion `vae` slot must have no forced default_ref");
        assert_eq!(vae.components, &["vae_decoder"]);

        let primary_slots: Vec<&str> = slots
            .iter()
            .filter(|s| s.required && s.primary == Some(true))
            .map(|s| s.name)
            .collect();
        assert_eq!(primary_slots, vec!["model"]);
    }

    #[test]
    fn qwen_image_2_canvas_recommended_steps_and_strict_quant_recipes() {
        use sha2::{Digest, Sha256};

        fn canonical_compact_json(v: &serde_json::Value) -> String {
            match v {
                serde_json::Value::Object(map) => {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    let parts: Vec<String> = keys
                        .into_iter()
                        .map(|k| {
                            format!(
                                "{}:{}",
                                serde_json::to_string(k).unwrap(),
                                canonical_compact_json(&map[k])
                            )
                        })
                        .collect();
                    format!("{{{}}}", parts.join(","))
                }
                serde_json::Value::Array(items) => {
                    let parts: Vec<String> = items.iter().map(canonical_compact_json).collect();
                    format!("[{}]", parts.join(","))
                }
                other => serde_json::to_string(other).unwrap(),
            }
        }

        let spec = &models::qwen_image_2::SPEC;
        let canvas = spec.canvas.expect("qwen-image-2 canvas policy");
        assert_eq!(
            (canvas.grid, canvas.min_side, canvas.max_side, canvas.max_mp, canvas.default_mp),
            (32, 64, 8192, 16.0, 4.0)
        );
        let rec = spec
            .prompting
            .recommended
            .expect("qwen-image-2 recommended defaults");
        assert_eq!(rec.steps, Some(40));

        let recipe_names: Vec<&str> = spec.recipes.iter().map(|r| r.name).collect();
        assert_eq!(recipe_names, ["int8", "w4a8"]);
        for recipe in spec.recipes {
            assert!(
                recipe.calibrate.is_none(),
                "qwen-image-2 recipe {} must not reference Python calibrator",
                recipe.name
            );
            assert!(
                recipe
                    .plan
                    .include
                    .contains(&"text_encoder.blk.*.attn_[qkv].weight")
                    && recipe
                        .plan
                        .include
                        .contains(&"text_encoder.blk.*.attn_output.weight"),
                "qwen-image-2 recipe {} must tighten TE attention include globs",
                recipe.name
            );
            assert!(
                !recipe
                    .plan
                    .include
                    .contains(&"text_encoder.blk.*.attn_[qkvo]*.weight"),
                "qwen-image-2 recipe {} must not use loose attn_[qkvo]* glob",
                recipe.name
            );
        }

        let doc = spec.to_package_manifest_json();
        let recipes_json = doc["recipes"].as_array().expect("recipes array");
        assert_eq!(recipes_json.len(), 2);
        for recipe_json in recipes_json {
            let name = recipe_json["name"].as_str().unwrap();
            let canonical_plan = canonical_compact_json(&recipe_json["plan"]);
            let digest = Sha256::digest(canonical_plan.as_bytes());
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            let expected_fp = format!("sha256:{hex}");
            assert_eq!(
                recipe_json["fingerprint"].as_str(),
                Some(expected_fp.as_str()),
                "qwen-image-2 recipe {name} fingerprint must match sha256(canonical_json(plan))"
            );
        }

        let quantize_ep = spec.entrypoint("quantize").expect("quantize entrypoint");
        assert_eq!(quantize_ep.export, None, "non-calibrated quantize uses default export");
        assert_eq!(quantize_ep.accelerator, Some(false), "CPU quantize does not require GPU");
        let slot_names: Vec<&str> = quantize_ep
            .slots
            .expect("quantize slots")
            .iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(slot_names, ["source"]);
        let out_ids: Vec<&str> = quantize_ep
            .weights_outputs
            .iter()
            .map(|w| w.output_id)
            .collect();
        assert_eq!(out_ids, ["int8", "w4a8"]);
    }

    #[test]
    fn ph3_canvas_policy_upsampler_and_orbit_multi_ref_quality_and_loop_mode_match_audit3() {
        // Item 8: P-H3-Image CanvasPolicy matches actual 32 px grid / 256..=8192 / 16 MP spec.
        assert_eq!(
            models::p_h3_image::SPEC.canvas,
            Some(cozy_plugin_spec::CanvasPolicy {
                grid: 32,
                min_side: 256,
                max_side: 8192,
                max_mp: 16.0,
                default_mp: 4.0,
            })
        );

        // Item 5: P-H3-Image native upsampler uses inline MediaHeaderPrefix + Ph3Upsampler validation.
        let nr = models::p_h3_image::SPEC
            .prompting
            .native_rewriter
            .expect("p-h3-image native rewriter");
        assert_eq!(
            nr.user_i2i,
            cozy_plugin_spec::NativeUserFormat::MediaHeaderPrefix {
                item_template: "<Picture {n}>: <__media__>",
                draft_prefix: Some("Edit <Picture 1>. "),
            }
        );
        assert_eq!(nr.unwrap, cozy_plugin_spec::NativeOutputUnwrapSpec::Ph3Upsampler);

        // Items 1 & 3: Orbit allows multiple image references and exposes quality + loop_mode.
        let orbit_default = models::orbit::OrbitInput::from_wire_value(json!({
            "prompt": {
                "text": "Turn around <hero> matching details from <back>",
                "references": [
                    { "key": "hero", "type": "image", "file": "sha256:1111" },
                    { "key": "back", "type": "image", "file": "sha256:2222" }
                ]
            }
        }))
        .expect("orbit must accept multiple reference views");
        assert_eq!(orbit_default.prompt.references.len(), 2);
        assert_eq!(orbit_default.quality, models::minimax_h3::H3Quality::Standard);
        assert_eq!(orbit_default.loop_mode, models::orbit::OrbitLoopMode::Pinned);

        let orbit_bridged_full = models::orbit::OrbitInput::from_wire_value(json!({
            "prompt": {
                "text": "<hero>",
                "references": [{ "key": "hero", "type": "image", "file": "sha256:1111" }]
            },
            "quality": "full",
            "loop_mode": "bridged"
        }))
        .expect("orbit must accept quality=full and loop_mode=bridged");
        assert_eq!(orbit_bridged_full.quality, models::minimax_h3::H3Quality::Full);
        assert_eq!(orbit_bridged_full.loop_mode, models::orbit::OrbitLoopMode::Bridged);
    }

    #[test]
    fn seedvr2_and_relayvsr_recipes_restrict_quantization_to_transformer_block_linears() {
        // SeedVR2 upscale_image keeps "adain" color correction default.
        let img_in = models::seedvr2::UpscaleImageInput::from_wire_value(json!({
            "image": "sha256:abc123"
        }))
        .expect("seedvr2 upscale_image defaults");
        assert_eq!(img_in.color_correction, "adain");

        // Minimal fnmatch-compatible glob matcher (`*`, `[...]`) matching `tensorfs_tools::quantize::glob_match`.
        fn glob_match(pat: &str, text: &str) -> bool {
            let p: Vec<char> = pat.chars().collect();
            let t: Vec<char> = text.chars().collect();
            fn rec(p: &[char], t: &[char]) -> bool {
                if p.is_empty() {
                    return t.is_empty();
                }
                if p[0] == '*' {
                    return rec(&p[1..], t) || (!t.is_empty() && rec(p, &t[1..]));
                }
                if t.is_empty() {
                    return false;
                }
                if p[0] == '['
                    && let Some(end) = p[1..].iter().position(|&c| c == ']')
                {
                    let cls = &p[1..1 + end];
                    return cls.contains(&t[0]) && rec(&p[2 + end..], &t[1..]);
                }
                p[0] == t[0] && rec(&p[1..], &t[1..])
            }
            rec(&p, &t)
        }
        let matches_recipe = |r: &cozy_plugin_spec::RecipeSpec, comp: &str, key: &str| {
            r.plan.components.contains(&comp)
                && r.plan
                    .include
                    .iter()
                    .any(|pat| glob_match(pat, &format!("{comp}.{key}")))
        };

        // Canonical sorted compact JSON SHA-256 fingerprint of each emitted recipe `plan`.
        fn canonical_json_value(v: &serde_json::Value) -> serde_json::Value {
            match v {
                serde_json::Value::Object(map) => {
                    let sorted: std::collections::BTreeMap<String, serde_json::Value> = map
                        .iter()
                        .map(|(k, val)| (k.clone(), canonical_json_value(val)))
                        .collect();
                    serde_json::Value::Object(sorted.into_iter().collect())
                }
                serde_json::Value::Array(arr) => {
                    serde_json::Value::Array(arr.iter().map(canonical_json_value).collect())
                }
                other => other.clone(),
            }
        }
        fn plan_sha256(plan: &serde_json::Value) -> String {
            let canonical = serde_json::to_string(&canonical_json_value(plan))
                .expect("serialize canonical recipe plan");
            let digest = aws_lc_rs::digest::digest(
                &aws_lc_rs::digest::SHA256,
                canonical.as_bytes(),
            );
            let mut hex = String::with_capacity("sha256:".len() + 64);
            hex.push_str("sha256:");
            for b in digest.as_ref() {
                use std::fmt::Write as _;
                let _ = write!(hex, "{b:02x}");
            }
            hex
        }
        for spec in [&models::seedvr2::SPEC, &models::relayvsr::SPEC] {
            let doc = spec.to_package_manifest_json();
            let recipes = doc["recipes"].as_array().expect("manifest recipes array");
            assert_eq!(recipes.len(), spec.recipes.len());
            for (raw, recipe) in recipes.iter().zip(spec.recipes.iter()) {
                let expected = plan_sha256(&raw["plan"]);
                assert_eq!(
                    recipe.fingerprint, expected,
                    "{} recipe `{}` fingerprint must match canonical sha256(plan)",
                    spec.id, recipe.name
                );
                assert_eq!(
                    raw["fingerprint"].as_str(),
                    Some(expected.as_str()),
                    "{} manifest recipe `{}` fingerprint must match canonical sha256(plan)",
                    spec.id,
                    recipe.name
                );
            }
        }

        // SeedVR2: ONLY `dit` block attention & MLP linear weights are quantized.
        assert_eq!(models::seedvr2::SPEC.recipes.len(), 2);
        for recipe in models::seedvr2::SPEC.recipes {
            assert_eq!(recipe.plan.components, ["dit"]);
            for included in [
                "blocks.0.attn.proj_qkv.vid.weight",
                "blocks.0.attn.proj_qkv.txt.weight",
                "blocks.35.attn.proj_out.vid.weight",
                "blocks.35.attn.proj_out.txt.weight",
                "blocks.12.mlp.vid.proj_in.weight",
                "blocks.12.mlp.vid.proj_out.weight",
                "blocks.12.mlp.txt.proj_in.weight",
                "blocks.12.mlp.txt.proj_out.weight",
            ] {
                assert!(
                    matches_recipe(recipe, "dit", included),
                    "seedvr2/{} must include dit.{included}",
                    recipe.name
                );
            }
            for (comp, protected) in [
                ("vae", "encoder.conv_in.weight"),
                ("vae", "decoder.mid_block.attentions.0.to_q.weight"),
                ("conditioning", "positive"),
                ("dit", "emb_in.proj_in.weight"),
                ("dit", "emb_in.proj_out.weight"),
                ("dit", "txt_in.weight"),
                ("dit", "vid_in.proj.weight"),
                ("dit", "vid_out.proj.weight"),
                ("dit", "blocks.0.ada.vid.attn_scale"),
                ("dit", "blocks.0.attn.norm_q.vid.weight"),
                ("dit", "blocks.0.attn.proj_out.vid.bias"),
                ("dit", "blocks.0.mlp.vid.proj_in.bias"),
            ] {
                assert!(
                    !matches_recipe(recipe, comp, protected),
                    "seedvr2/{} must NOT quantize {comp}.{protected}",
                    recipe.name
                );
            }
        }

        // RelayVSR: ONLY `wan` block attn1/attn2 & ffn linear weights are quantized.
        assert_eq!(models::relayvsr::SPEC.recipes.len(), 2);
        for recipe in models::relayvsr::SPEC.recipes {
            assert_eq!(recipe.plan.components, ["wan"]);
            for included in [
                "blocks.0.attn1.to_q.weight",
                "blocks.0.attn1.to_k.weight",
                "blocks.0.attn1.to_v.weight",
                "blocks.0.attn1.to_out.0.weight",
                "blocks.29.attn2.to_q.weight",
                "blocks.29.attn2.to_k.weight",
                "blocks.29.attn2.to_v.weight",
                "blocks.29.attn2.to_out.0.weight",
                "blocks.15.ffn.net.0.proj.weight",
                "blocks.15.ffn.net.2.weight",
            ] {
                assert!(
                    matches_recipe(recipe, "wan", included),
                    "relayvsr/{} must include wan.{included}",
                    recipe.name
                );
            }
            for (comp, protected) in [
                ("flash", "blocks.0.attn.to_q.weight"),
                ("flash", "lr_encoder.0.weight"),
                ("wan", "prompt_embeds"),
                ("wan", "patch_embedding.weight"),
                ("wan", "condition_embedder.time_embedder.linear_1.weight"),
                ("wan", "condition_embedder.time_proj.weight"),
                ("wan", "condition_embedder.text_embedder.linear_1.weight"),
                ("wan", "lq_proj.conv1.weight"),
                ("wan", "lq_proj.out_proj.weight"),
                ("wan", "scale_shift_table"),
                ("wan", "blocks.0.scale_shift_table"),
                ("wan", "blocks.0.norm2.weight"),
                ("wan", "blocks.0.attn1.norm_q.weight"),
                ("wan", "blocks.0.attn1.to_q.bias"),
                ("wan", "proj_out.weight"),
            ] {
                assert!(
                    !matches_recipe(recipe, comp, protected),
                    "relayvsr/{} must NOT quantize {comp}.{protected}",
                    recipe.name
                );
            }
        }
    }

    #[test]
    fn qwen4_and_qwen3_5_recipe_fingerprints_match_canonical_plan_sha256() {
        use sha2::{Digest, Sha256};

        fn sort_json(value: &serde_json::Value) -> serde_json::Value {
            match value {
                serde_json::Value::Object(map) => {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    let mut out = serde_json::Map::with_capacity(map.len());
                    for k in keys {
                        out.insert(k.clone(), sort_json(&map[k]));
                    }
                    serde_json::Value::Object(out)
                }
                serde_json::Value::Array(items) => {
                    serde_json::Value::Array(items.iter().map(sort_json).collect())
                }
                other => other.clone(),
            }
        }

        for id in ["_/qwen4", "_/qwen3.5"] {
            let spec = find_spec(id).unwrap_or_else(|| panic!("missing spec {id}"));
            let doc = spec.to_package_manifest_json();
            let recipes = doc["recipes"]
                .as_array()
                .unwrap_or_else(|| panic!("{id} manifest missing recipes array"));
            assert_eq!(recipes.len(), 2, "{id} must expose q8_0 and q4_k recipes");
            for recipe in recipes {
                let name = recipe["name"].as_str().expect("recipe name");
                let fp = recipe["fingerprint"].as_str().expect("recipe fingerprint");
                let canonical = serde_json::to_string(&sort_json(&recipe["plan"]))
                    .expect("serialize canonical recipe plan");
                let digest = Sha256::digest(canonical.as_bytes());
                let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
                let expected = format!("sha256:{hex}");
                assert_eq!(
                    fp, expected,
                    "{id} recipe {name:?} fingerprint must equal canonical sorted compact JSON SHA-256 of plan ({canonical})"
                );
            }
        }
    }
}
