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
/// versioned ref (`_/flux-2@0.13.2`), or alias (`flux-3-klein`, `upscale-dat2`).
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
    fn catalog_contains_all_27_unique_builtin_models() {
        assert_eq!(CATALOG.len(), 27);
        assert_eq!(ALL_SPECS.len(), 27);
        assert_eq!(strassen_specs().count(), 23);
        assert_eq!(llm_specs().count(), 4);

        let mut ids = HashSet::new();
        let mut apps = HashSet::new();
        for spec in CATALOG {
            assert!(ids.insert(spec.id), "duplicate model id {}", spec.id);
            assert!(
                apps.insert(spec.application),
                "duplicate application {}",
                spec.application
            );
            assert!(!spec.release.is_empty(), "{} missing release", spec.id);
            assert!(spec.revision >= 1, "{} revision must be >= 1", spec.id);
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
        assert_eq!(spec.release, "0.13.2");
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
        assert_eq!(find_spec("flux-2").map(|s| s.id), Some("_/flux-2"));
        assert_eq!(find_spec("_/flux-2@0.13.2").map(|s| s.id), Some("_/flux-2"));
        assert_eq!(
            find_spec("flux-3-klein").map(|s| s.id),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find_spec("upscale-dat2").map(|s| s.id),
            Some("_/upscale-models")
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
        let flux2_img = models::flux_2::ImageInput::from_wire_value(json!({
            "prompt": "A serene alpine lake at sunrise",
            "megapixels": 4
        }))
        .expect("flux-2 image input parses");
        assert!(flux2_img.turbo);
        assert_eq!(flux2_img.megapixels, 4);
        assert_eq!(flux2_img.prompt.text, "A serene alpine lake at sunrise");

        let retired_instr = models::flux_2::ImageInput::from_wire_value(json!({
            "instructions": "A serene alpine lake at sunrise"
        }))
        .unwrap_err();
        assert!(
            matches!(retired_instr, SchemaError::RetiredField { ref field, .. } if field == "instructions"),
            "expected RetiredField for instructions, got {retired_instr:?}"
        );

        let bad_mp = models::flux_2::ImageInput::from_wire_value(json!({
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
            targets::upscale_models::UPSCALE_IMAGE,
            "upscale-models/upscale_image"
        );
        assert!(targets::is_known_target(
            targets::upscale_models::UPSCALE_IMAGE
        ));
        assert!(!targets::is_known_target("seedvr/upscale"));
        assert!(targets::find_target("flux.3-klein/image").is_some());
    }

    #[test]
    fn face_identity_requires_references_and_refine_embedder_slot() {
        let spec = &models::face_identity::SPEC;
        let extract_ep = spec.entrypoint("extract_faces").expect("extract_faces entrypoint");
        let extract_refs = extract_ep.fields.iter().find(|f| f.name == "references").expect("extract references");
        assert!(extract_refs.required, "extract_faces.references must be required");
        let refine_ep = spec.entrypoint("refine_faces").expect("refine_faces entrypoint");
        let refine_refs = refine_ep.fields.iter().find(|f| f.name == "references").expect("refine references");
        assert!(refine_refs.required, "refine_faces.references must be required");

        let embedder_slot = refine_ep
            .slots
            .expect("refine_faces slots")
            .iter()
            .find(|s| s.name == "face_embedder")
            .expect("face_embedder slot");
        assert!(embedder_slot.required);
        assert_eq!(embedder_slot.default_ref, Some("fal/auraface@0.1.1"));
        assert_eq!(embedder_slot.needs, None);

        let doc = spec.to_package_manifest_json();
        let refine_fn = doc["functions"]
            .as_array()
            .expect("functions array")
            .iter()
            .find(|f| f["name"] == "refine_faces")
            .expect("refine_faces function");
        let embedder_json = refine_fn["models"]
            .as_array()
            .expect("refine_faces models")
            .iter()
            .find(|m| m["slot"] == "face_embedder")
            .expect("face_embedder model JSON");
        assert_eq!(embedder_json.get("on_demand"), None);
        assert_eq!(embedder_json["default"], json!("fal/auraface@0.1.1"));
        assert_eq!(embedder_json.get("needs"), None);
    }

    #[test]
    fn minimax_h3_image_pe_and_ideogram_4_6_magic_prompt_match_upstream_specs() {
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

        let ideo = models::ideogram_4_6::SPEC.prompting.native_rewriter.expect("ideogram native_rewriter");
        assert_eq!((ideo.top_k, ideo.temperature, ideo.top_p), (Some(20), 0.7, Some(0.8)));
        assert_eq!(ideo.stop, &["<|im_end|>", "<|endoftext|>"]);
        // Single-call 0.28 parity: no extra stage-1 brief LLM call.
        assert!(ideo.t2i_brief_system.is_none());
        assert!(matches!(ideo.system_t2i, NativeSystemPrompt::Static(s) if s.contains("compositional_deconstruction")));
        let doc = models::ideogram_4_6::SPEC.to_package_manifest_json();
        let nr = &doc["prompting"]["image"]["default"]["native_rewriter"];
        assert_eq!(nr["top_k"], json!(20));
        assert!(nr.get("t2i_brief_system").is_none());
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
            &models::anima::SPEC,
            &models::fibo_2::SPEC,
            &models::flux_2::SPEC,
            &models::flux_3_klein::SPEC,
            &models::hidream_o1::SPEC,
            &models::hunyuan_image_3::SPEC,
            &models::hy_nomas::SPEC,
            &models::ideogram_4_6::SPEC,
            &models::kandinsky_6::SPEC,
            &models::krea_2::SPEC,
            &models::ltx_2_5::SPEC,
            &models::minimax_h3::SPEC,
            &models::minimax_h3_image::SPEC,
            &models::moss_image::SPEC,
            &models::orbit::SPEC,
            &models::p_h3_image::SPEC,
            &models::qwen3::SPEC,
            &models::qwen3_5::SPEC,
            &models::qwen3_6::SPEC,
            &models::qwen4::SPEC,
            &models::qwen_image_2::SPEC,
            &models::sdxl::SPEC,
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
                matches!(models::sdxl::GenerateInput::from_wire_value(json!({ (key): 1 })), Err(SchemaError::UnknownField { .. })),
                "sdxl/generate must refuse `{key}`"
            );
        }
        // LTX-2.5's schedule is fixed: it refuses `num_inference_steps` loudly rather than ignoring it.
        assert!(matches!(
            models::ltx_2_5::SPEC.check_retired_field(Some("generate"), "num_inference_steps"),
            Err(SchemaError::RetiredField { .. })
        ));
    }

    #[test]
    fn ltx_2_5_native_rewriter_uses_on_demand_generative_gemma4_expander_not_encode_only_text_encoder() {
        let nr = models::ltx_2_5::SPEC
            .prompting
            .native_rewriter
            .expect("ltx-2.5 native_rewriter");
        assert_eq!(nr.t2i_slots, &["expander"]);
        assert_eq!(nr.i2i_slots, &["expander"]);
        assert!(!nr.t2i_slots.contains(&"text_encoder"));
        assert!(!nr.i2i_slots.contains(&"text_encoder"));

        let gen_ep = models::ltx_2_5::SPEC
            .entrypoints
            .iter()
            .find(|ep| ep.name == "generate")
            .expect("ltx-2.5 generate entrypoint");
        let slots = gen_ep.slots.expect("ltx-2.5 generate slots");
        let expander = slots
            .iter()
            .find(|s| s.name == "expander")
            .expect("ltx-2.5 expander slot");
        assert!(!expander.required);
        assert_eq!(expander.default_ref, Some("google/gemma-4-e2b-it@0.2.0"));
        assert_eq!(expander.needs, Some("false"));
        assert_eq!(expander.components, &["model"]);

        let te = slots
            .iter()
            .find(|s| s.name == "text_encoder")
            .expect("ltx-2.5 text_encoder slot");
        assert!(te.required);
        assert_eq!(
            te.default_ref,
            Some("igorls/gemma-4-12b-it-heretic-v1-ltx-2.5@0.1.0")
        );
    }

    /// One request vocabulary (xs-282): no field is named by a Diffusers word; Kandinsky-6 takes `guidance` like the rest.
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
        let k6 = models::kandinsky_6::GenerateInput::from_wire_value(json!({"guidance": 4.0})).expect("kandinsky-6 takes `guidance`");
        assert_eq!(k6.guidance, Some(4.0));
    }

    #[test]
    fn prompt_guide_markdown_is_exported_in_package_manifests_for_core_models() {
        let required: &[(&str, &[&str])] = &[
            ("_/flux.3-klein", &["image 1", "image 2"]),
            ("_/qwen-image-2", &["<image1>", "<image2>"]),
            ("_/minimax-h3", &["subject_definitions:", "retention_analysis:"]),
            ("_/minimax-h3-image", &["<Picture 1>", "<Subject 1>", "role: \"edit\""]),
            ("_/p-h3-image", &["Edit <Picture 1>.", "<Picture 2>"]),
        ];
        for &(id, expected_tokens) in required {
            let spec = find_spec(id).unwrap_or_else(|| panic!("missing catalog spec for {id}"));
            let guide = spec
                .prompt_guide
                .unwrap_or_else(|| panic!("{id} must export prompt_guide from PROMPT_GUIDE*.md"));
            assert!(!guide.trim().is_empty(), "{id} prompt_guide must be non-empty");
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
            (&models::anima::SPEC, "generate"),
            (&models::anima::SPEC, "image"),
            (&models::minimax_h3::SPEC, "regenerate_shot"),
            (&models::minimax_h3::SPEC, "upscale"),
            (&models::moss_image::SPEC, "image_to_image"),
            (&models::sdxl::SPEC, "generate"),
            (&models::sdxl::SPEC, "image"),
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
        assert!(total_recipes >= 60, "expected full catalog recipe coverage, got {total_recipes}");

        // Shared GGML exclude lists stay consistent.
        assert_eq!(shared::GGML_DEFAULT_EXCLUDES.len(), 10);
        assert_eq!(shared::GGML_SSM_DEFAULT_EXCLUDES.len(), 12);
        assert!(shared::GGML_SSM_DEFAULT_EXCLUDES.starts_with(shared::GGML_DEFAULT_EXCLUDES));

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
        assert_eq!(checked_tfs_families, 15);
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
            assert!(
                !caps.is_interactive(),
                "{}/quantize must NOT declare Interactive priority",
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
            quantize_count >= 20,
            "expected at least 20 built-in quantize entrypoints, found {quantize_count}"
        );
        for flagship in ["_/qwen-image-2", "_/p-h3-image", "_/minimax-h3-image", "_/qwen4", "_/flux.3-klein"] {
            let spec = find_spec(flagship).expect("flagship spec");
            let caps = spec.entrypoint_capabilities("quantize");
            assert!(caps.ephemeral_outputs, "{flagship}/quantize must be ephemeral");
            assert_eq!(caps.concurrency, ConcurrencyMode::Exclusive, "{flagship}/quantize must be exclusive");
        }
    }
}
