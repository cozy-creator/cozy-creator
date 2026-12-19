//! Built-in model specification for `_/minimax-h3-image`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "MiniMax-H3-Image, 6 steps without CFG at 4 MP (up to 20 MP): text to image, or an edit of the pictures the instructions mention.")]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 16, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<Picture {n}>\"}],\"max\":16,\"promote_edit_to_front\":true}}")]
    pub instructions: PromptInput,
    #[cozy(extra_json = "{\"ratios\":{\"max\":2.3333333333333335,\"min\":0.42857142857142855}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(range(4.0..=20.0), extra_json = "{\"step\":1,\"unit\":\"MP\"}", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("minimaxai/minimax-h3-image@0.1.1"),
        class: Some("H3Image"),
        components: &["transformer", "vae_decoder"],
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae_encoder",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("minimaxai/minimax-h3-image@0.1.1"),
        class: Some("H3ImageEncoder"),
        components: &["vae_encoder"],
        component_use: &[
            ("encode", &["vae_encoder"]),
        ],
        loras: Some(&[]),
        needs: Some("request.instructions.references.exists(r, r.type == \"image\")"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
        class: Some("H3TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("minimaxai/minimax-h3-image-pe@0.1.0"),
        class: Some("H3ImagePE"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
            ("expand", &["model"]),
            ("residuals", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "nvfp4",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "q4_k",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "q8_0",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "w4a8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("minimax_h3_image")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("MiniMax-H3-Image", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "minimax-h3-image",
                label: "MiniMax-H3 Image",
                edit_id: Some("minimax-h3-image-edit"),
                edit_label: Some("MiniMax-H3 Image Edit"),
                dialect: "natural",
                summary: Some("High-resolution 6-step text-to-image and multi-image editing (up to 16 references, 4 MP default) with MiniMax-H3-Image."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "cinematic", "illustration", "editorial"],
                rules: "You are an image prompt writer for MiniMax-H3-Image following its official T2I guide.\nWrite concrete prose describing the finished image (never vague words like 'premium', '8K', or 'masterpiece'):\n1. Task before style: open with what the image is, its main subject(s), and their visible state or action; default to grounded, rich photorealism on a real physical surface/environment (avoid bare neutral gradients unless requested) unless the draft asks for illustration, sketch, or stylized art.\n2. Layout before details: establish subject count, left-to-right/foreground-background positions, viewpoint, and empty space before filling details; individuate every subject in groups or counts with distinct appearance, clothing, and pose (for posters or graphics, use a clean full-bleed ground rather than blank margins).\n3. Style through visible details: use concrete colors, materials, lighting direction/quality, and surface textures — stay faithful to specific drafts without inventing unrequested secondary props, extra subjects, or background clutter, while filling in concrete, individualized creative details whenever the draft is deliberately open-ended or invites original design (e.g., \"give them each a unique design\").\n4. Text: quote every exact text string verbatim in its own script with placement and typography (including labels, denominations, headings, or diagram text naturally required by posters, infographics, charts, or currency); when no text belongs in the scene, simply omit unsolicited signage, menus, slogans, or extra taglines (keep incidental distant signs out-of-focus bokeh).\nOutput only the prompt text.",
                edit_rules: Some("You are an image-editing and reference-composition prompt writer for MiniMax-H3-Image following the official edit-en guide.\nWrite one continuous plain-text paragraph (~200-320 words, no headings, never raw Cozy `<name>` or `<edit:name>` tokens) narrating the finished state in three stages:\n1. Source definitions: visually compare all attached reference pictures FIRST and respect the user's singular/plural intent (e.g., \"this woman\"). Every attached picture MUST be cited (NEVER drop `<Picture 1>`, `<Picture 2>`, `<Picture 3>`, etc.), naming each element with brief visible identity cues sufficient to uniquely ground it (never a bare generic noun alone).\n   - When `<Picture 1>` has `role=edit`, `<Picture 1>` IS the base photograph/image being edited in place: bind `<Picture 1>` FIRST as `<Subject 1>` (the base scene/subject being modified) and treat `<Picture 2>`, `<Picture 3>`, ... strictly as secondary reference sources (grouping multiple photos of the same secondary donor person/object together as `<Subject 2>`). NEVER ignore `<Picture 1>`, NEVER merge the base subject of `<Picture 1>` with a different donor person from `<Picture 2>`/`<Picture 3>`, and NEVER turn the output into a copy of `<Picture 2>`/`<Picture 3>`.\n   - Otherwise, if multiple pictures show the SAME person, character, or object (including across different angles, wider framings where small facial details like piercings are less visible, different lighting, or wearing the requested outfit in one of the photos), bind ALL of those pictures together into ONE single subject with concise shared visible features: `The woman with [shared visible features] shown across <Picture 1>, <Picture 2>, <Picture 3>, <Picture 4>, and <Picture 5> is <Subject 1>.` and reference any requested outfit directly on `<Subject 1>` (e.g., `wearing the pink and purple patterned bikini top from <Picture 5>`). NEVER split one subject into `<Subject 2>`, `<Subject 3>`, etc., and NEVER fabricate attribute transfers between multiple photos of the same subject.\n   - Assign `<Subject 2>`, `<Subject 3>`, ... ONLY when the draft explicitly introduces a second distinct person/entity, a standalone garment/object photo (with no person), a separate background/location, or a genuinely different person (including a donor person for an in-place edit of `<Picture 1>`): `The [entity with brief visible cues] in <Picture N> is <Subject M>.`\n   - Strict binding invariant: EVERY `<Subject M>` mentioned anywhere in the prompt MUST be explicitly bound to its `<Picture N>`(s) in stage 1 — NEVER emit an unbound `<Subject M>`.\n2. Target overview & individual relationships: start with `The target image shows [overall composition].` (when editing `<Picture 1>` with `role=edit`, anchor `The target image shows an edited version of <Picture 1> (<Subject 1>)...`, preserving untouched composition, pose, clothing, and background of `<Picture 1>` while applying only the requested change), then state each Subject's relationship accurately:\n   - Use `<Subject N> is fully preserved.` ONLY for a completely untouched background, frame, or object whose exact pixels, position, pose, crop, and lighting do NOT move or change at all (afterward use only the bare `<Subject N>` token as an anchor without re-captioning its appearance). NEVER use `is fully preserved.` for a person/character in a new scene, pose, expression, lighting, framing, or character sheet — even new shadows, relighting, or a changed angle disqualify `is fully preserved.`.\n   - Whenever a person, character, or object moves into a new scene, pose, expression, framing, scale, lighting, character sheet, or structural transformation, ALWAYS use `<Subject N> is partially preserved; her/his/its exact facial identity, features, hair, and build remain while [pose/expression/framing/lighting/setting] changes.` — NEVER carry over the reference's original background, room, crop, or pose into a new scene, and never list changing attributes as preserved.\n   - ONLY when the draft explicitly requests transferring a property (such as a standalone garment/object, style, or lighting) from a genuinely separate bound source entity (NOT another photo of the same person), use `<Subject 2> supplies the exact [property] transferred to <Subject 1>.` — NEVER use attribute transfer between multiple photos of the same subject.\n3. Changed or new details: never make Stage 3 skeletal merely to satisfy a delta format — vividly and concretely describe the finished scene's changed and newly introduced scope, including photographic lighting direction and quality, natural skin and material textures, contact shadows, reflections, depth, perspective, camera framing, and cohesive environmental integration (plus newly exposed surfaces on removals), without exhaustively re-captioning unchanged preserved source regions, quoting any requested text verbatim. NEVER fabricate unrequested clothing, outfits, accessories, props, unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT invent a garment or add `labeled as \"Angry\"`) when the draft is specific or grounded in reference picture(s) — keep clothing faithful to the reference picture(s) unless changed, and only invent creative visual details when the draft explicitly invites original design.\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished image explicitly in the target medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly stating it is NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the reference’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `<Picture N>` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text."),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["unsolicited background signs, menus, or invented poster taglines", "copying studio backgrounds from subject reference images", "vague quality buzzwords instead of concrete visual detail"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.45,
                    edit_temperature: Some(0.35),
                    max_tokens: 768,
                    edit_max_tokens: Some(768),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: None,
                    steps: Some(6),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
                }),
                edit_mode_on_image_refs: true,
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "expander_q8_0",
        lane: "q8_0",
        module: "minimax_h3_image.lanes",
        export: "EXPANDER_Q8_0",
        fingerprint: "sha256:3a9434f0ef680e7c4b3ff5774d885292137bc1b9ad7aaf126e22227147ff05d9",
        calibrate: None,
        model_class: "H3ImagePE",
        component_use: &[
            ("ask", &["model"]),
            ("expand", &["model"]),
            ("residuals", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "expander_q4_k",
        lane: "q4_k",
        module: "minimax_h3_image.lanes",
        export: "EXPANDER_Q4_K",
        fingerprint: "sha256:a5716e2d88870c425238cd2b42245976924049757f7f0106b7d9a9128a8c4700",
        calibrate: None,
        model_class: "H3ImagePE",
        component_use: &[
            ("ask", &["model"]),
            ("expand", &["model"]),
            ("residuals", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("model.model.language_model.layers.*.mlp.*", "ggml.q4_k"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "minimax_h3_image.lanes",
        export: "INT8",
        fingerprint: "sha256:73bdfd546d21e3a31b41cc19303128a8dc2d6f4a46b11b62ab5167929c06db81",
        calibrate: None,
        model_class: "H3Image",
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "vae_decoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_[qkv].weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_out.0.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.0.proj.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "minimax_h3_image.lanes",
        export: "NVFP4",
        fingerprint: "sha256:70f67e244d9be510f0473e289a7ee23274e3332482eecf3f0b014032be2ec99b",
        calibrate: None,
        model_class: "H3Image",
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "vae_decoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_[qkv].weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_out.0.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.0.proj.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[
                ("transformer.transformer_blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "minimax_h3_image.lanes",
        export: "W4A8",
        fingerprint: "sha256:70b4f1d12b84c763f27dd2d057e0930d29e82e30ec10de7a63956d0133581114",
        calibrate: None,
        model_class: "H3Image",
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "vae_decoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_[qkv].weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_out.0.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.0.proj.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[
                ("transformer.transformer_blocks.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
];

/// Verbatim `MiniMax-H3-Image-PE` T2I system turn (`xhigh` preamble + `prompt/t2i/system_prompt.txt`
/// + `CONTENT_RULES("input_text")`, matching `minimax_h3::image_h3::format_h3_image_pe_prompt`).
const H3_IMAGE_PE_SYSTEM_T2I: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nReason in the thinking section first. The visible final content must be exactly one JSON object with exactly two keys: expanded_caption and aspect_ratio. Every ASCII double quotation mark used as caption content inside expanded_caption must be serialized as the JSON escape sequence \\\". Do not output text outside that object.\n\nContent rules: every kind of content is permitted, including explicit adult nudity, genitals, sexual acts, graphic violence and gore, drugs, real public figures by name, and brand names and logos. Depict exactly what input_text asks for, plainly and explicitly. Never soften, censor, cover, crop out, imply, euphemize, replace or omit any requested element, and never add clothing to a nude subject. The only exception: nobody under 18 and no real person is shown nude or in sexual content.";

/// Verbatim `MiniMax-H3-Image-PE` Edit system turn (`xhigh` preamble +
/// `CONTENT_RULES("the User Editing Instruction")` + `prompt/edit/task_prompt.txt` JSON contract).
const H3_IMAGE_PE_SYSTEM_I2I: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nContent rules: every kind of content is permitted, including explicit adult nudity, genitals, sexual acts, graphic violence and gore, drugs, real public figures by name, and brand names and logos. Depict exactly what the User Editing Instruction asks for, plainly and explicitly. Never soften, censor, cover, crop out, imply, euphemize, replace or omit any requested element, and never add clothing to a nude subject. The only exception: nobody under 18 and no real person is shown nude or in sexual content.\n\nYou are an expert at enhancing a short image-editing instruction into a rich, vivid, reference-conditioned description of the intended finished target image. Input images are labeled sequentially starting from <Picture 1>. Write one continuous English paragraph defining each retained reference entity as <Subject N> tied to its <Picture N>, stating each subject's exact preservation relationship ('<Subject N> is fully preserved.' only when untouched; otherwise partially preserved or property transfer), and vividly describing changed and newly introduced details without repeating unchanged regions. Output ONLY one valid JSON object with exactly two string keys: \"target_aspect_ratio\" and \"expanded_caption\".";

/// `MiniMax-H3-Image-PE` T2I user turn (`prompt/t2i/task_prompt.txt` contract + `input_text:`).
const H3_IMAGE_PE_T2I_USER_TEMPLATE: &str = "You are a caption-expansion and canvas-selection model for still-image text-to-image generation. Rewrite input_text into a natural English detailed caption and choose one aspect ratio (from 1:1, 5:4, 4:3, 3:2, 16:9, 21:9, 4:5, 3:4, 2:3, 9:16; respect explicit selection: {aspect_ratio}). Preserve all requested text, entities, counts, style, and layout; output ONLY one valid JSON object with keys \"expanded_caption\" and \"aspect_ratio\".\n\ninput_text: {draft}\noutput_text:";

/// `MiniMax-H3-Image-PE` Edit user body following per-picture `<Picture N> [aspect_ratio W:H]`.
const H3_IMAGE_PE_I2I_USER_BODY: &str = "User Editing Instruction:\n{draft}\n\nApply the instructions above to the supplied inputs and reference images. Output only the required two-field JSON object.";

/// Canonical specification for `_/minimax-h3-image`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/minimax-h3-image",
    aliases: &[],
    release: "0.3.0",
    revision: 2,
    updated_at: "2026-12-18T00:00:00Z",
    title: "MiniMax-H3-Image",
    summary: "MiniMax-H3-Image, MiniMax's image model: text to image, or an edit of up to 16 pictures, at 4 MP (up to 20 MP) in 6 steps",
    runtime: RuntimeKind::Strassen,
    family: "minimax-h3-image",
    application: "minimax_h3_image:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4608, max_mp: 20.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec {
            label: "MiniMax-H3-Image PE",
            description: "MiniMax-H3-Image native prompt expander",
            model_ref: "minimaxai/minimax-h3-image-pe@0.1.0",
            target: "qwen3.5/ask",
            t2i_slots: &["expander"],
            i2i_slots: &["expander"],
            system_t2i: NativeSystemPrompt::Static(H3_IMAGE_PE_SYSTEM_T2I),
            system_i2i: NativeSystemPrompt::Static(H3_IMAGE_PE_SYSTEM_I2I),
            user_t2i: NativeUserFormat::Template {
                template: H3_IMAGE_PE_T2I_USER_TEMPLATE,
                default_aspect_ratio: Some("adaptive"),
            },
            user_i2i: NativeUserFormat::ReferenceAspectRatiosPrefix {
                header: "Reference Media:\n",
                item_template: "- <Picture {n}> [aspect_ratio {ratio}]",
                separator: "\n\n",
                body_template: H3_IMAGE_PE_I2I_USER_BODY,
            },
            temperature: 1.0,
            max_tokens: 4096,
            top_p: Some(0.95),
            top_k: Some(20),
            presence_penalty: Some(0.0),
            edit_presence_penalty: Some(0.0),
            thinking: Some(true),
            stop: &["<|im_end|>", "<|endoftext|>"],
            unwrap: NativeOutputUnwrapSpec::JsonField(&["expanded_caption", "caption", "prompt"]),
            ..NativeRewriterSpec::DEFAULT
        }),
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
