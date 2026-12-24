//! Shared typed input structs and constants reused across built-in model modules.

use cozy_plugin_spec::{
    ConcurrencyMode, EntrypointSpec, ModelInputs, OutputKind, RetiredFieldSpec, SlotKind,
    SlotSpec, WeightsOutputSpec, entrypoint_spec,
};
use serde::{Deserialize, Serialize};

/// Normalized `[0, 1]` crop rectangle for localized in-place editing (`<edit:name>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditFrame {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl EditFrame {
    #[inline]
    pub const fn to_rect(&self) -> [f64; 4] {
        [self.x, self.y, self.w, self.h]
    }
}

/// Canonical `type_json` override for `Option<EditFrame>` fields across image model catalogs.
pub const EDIT_FRAME_TYPE_JSON: &str = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}";

/// Canonical `type_json` override for `Option<f64>` fields.
pub const OPT_FLOAT_TYPE_JSON: &str = "{\"union\":[\"float\",\"null\"]}";

/// Canonical `type_json` override for `Option<i64>` fields.
pub const OPT_INT_TYPE_JSON: &str = "{\"union\":[\"int\",\"null\"]}";

/// Canonical `type_json` override for `Option<Value>` JSON map fields (`schema`).
pub const OPT_JSON_MAP_TYPE_JSON: &str = "{\"union\":[{\"map\":{\"key\":\"str\",\"value\":\"any\"}},\"null\"]}";

/// Canonical `type_json` override for batch LLM `prompts` lists.
pub const LLM_PROMPTS_TYPE_JSON: &str = "{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":1048576,\"min_length\":1},\"name\":\"text\",\"type\":\"str\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"images\",\"type\":{\"list\":{\"asset\":\"image\"}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"videos\",\"type\":{\"list\":{\"asset\":\"video\"}},\"wire\":\"optional\"}]}}";

/// Canonical `type_json` override for multi-turn LLM `ask` `messages` lists.
pub const LLM_MESSAGES_TYPE_JSON: &str = "{\"list\":{\"fields\":[{\"name\":\"role\",\"type\":{\"literal\":[\"system\",\"user\",\"assistant\",\"tool\"]}},{\"constraints\":{\"max_length\":1048576},\"default\":\"\",\"name\":\"text\",\"type\":\"str\",\"wire\":\"optional\"},{\"constraints\":{\"max_length\":1048576},\"default\":\"\",\"name\":\"thinking\",\"type\":\"str\",\"wire\":\"optional\"},{\"default\":[],\"name\":\"calls\",\"type\":{\"list\":{\"fields\":[{\"name\":\"id\",\"type\":\"str\"},{\"name\":\"name\",\"type\":\"str\"},{\"constraints\":{\"max_length\":1048576},\"name\":\"arguments\",\"type\":\"str\"}]}},\"wire\":\"optional\"},{\"default\":\"\",\"name\":\"call\",\"type\":\"str\",\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"images\",\"type\":{\"list\":{\"asset\":\"image\"}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"videos\",\"type\":{\"list\":{\"asset\":\"video\"}},\"wire\":\"optional\"}]}}";

/// Canonical `type_json` override for canvas LLM `write` `messages` lists.
pub const LLM_WRITE_MESSAGES_TYPE_JSON: &str = "{\"list\":{\"fields\":[{\"name\":\"role\",\"type\":{\"literal\":[\"system\",\"user\",\"assistant\",\"tool\"]}},{\"default\":\"\",\"name\":\"text\",\"type\":{\"prompt\":{\"kinds\":[\"image\",\"video\"]}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":1048576},\"default\":\"\",\"name\":\"thinking\",\"type\":\"str\",\"wire\":\"optional\"},{\"default\":[],\"name\":\"calls\",\"type\":{\"list\":{\"fields\":[{\"name\":\"id\",\"type\":\"str\"},{\"name\":\"name\",\"type\":\"str\"},{\"constraints\":{\"max_length\":1048576},\"name\":\"arguments\",\"type\":\"str\"}]}},\"wire\":\"optional\"},{\"default\":\"\",\"name\":\"call\",\"type\":\"str\",\"wire\":\"optional\"}]}}";

/// Canonical `extra_json` ratio clamp `[1/4, 4]` for `aspect_ratio` fields.
pub const RATIO_4_EXTRA_JSON: &str = "{\"ratios\":{\"max\":4,\"min\":0.25}}";

/// Canonical `extra_json` ratio clamp `[1/16, 16]` for `aspect_ratio` fields.
pub const RATIO_16_EXTRA_JSON: &str = "{\"ratios\":{\"max\":16,\"min\":0.0625}}";

/// Standard manifest [`WeightsOutputSpec`] for a quantized lane output.
pub const fn weights_output(output_id: &'static str) -> WeightsOutputSpec {
    WeightsOutputSpec {
        output_id,
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    }
}

/// Standard `fp8` + `int8` quantized lane manifest outputs.
pub const FP8_INT8_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("fp8"),
    weights_output("int8"),
];

/// Standard `q4_k` + `q8_0` GGML quantized lane manifest outputs.
pub const Q4K_Q80_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("q4_k"),
    weights_output("q8_0"),
];

/// Shared input contract for the built-in `quantize` recipe runner entrypoint.
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "quantize",
    summary = "The package's recipe that writes `lane` (or the one named `recipe`) from `source`; the lane's header records it (`provenance`)."
)]
pub struct QuantizeInput {
    pub lane: String,
    pub package: String,
    pub release: String,
    #[cozy(default = "")]
    pub recipe: String,
}

/// Standard raw-checkpoint `source` slot used by CPU `quantize` entrypoints.
pub const QUANTIZE_SOURCE_SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "source",
    kind: SlotKind::Weights,
    required: true,
    class: Some("Model"),
    weights: true,
    encoded_leaves: Some("accept"),
    ..SlotSpec::EMPTY
}];

/// Standard CPU `quantize` [`EntrypointSpec`] parameterized by its emitted lane outputs.
pub const fn quantize_entrypoint(
    weights_outputs: &'static [WeightsOutputSpec],
) -> EntrypointSpec {
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_concurrency(ConcurrencyMode::Exclusive)
        .with_ephemeral_outputs(true)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(weights_outputs)
}

/// Standard `{"input":"model"}` result schema for `quantize` entrypoints.
pub const MODEL_RESULT_JSON: &str = r#"{"input":"model"}"#;

/// Standard `{"fields":[{"name":"texts","type":{"list":"str"}}]}` result schema for VLM `ask`/`caption`.
pub const TEXTS_RESULT_JSON: &str = r#"{"fields":[{"name":"texts","type":{"list":"str"}}]}"#;

/// Standard `{"fields":[{"name":"text","type":"str"}]}` result schema for VLM `write`/`caption`.
pub const TEXT_RESULT_JSON: &str = r#"{"fields":[{"name":"text","type":"str"}]}"#;

/// Standard image `result` schema with `image`, `width`, `height`, `seed`, `prompt`.
pub const IMAGE_RESULT_JSON: &str = r#"{"fields":[{"asset_bound":{"max_bytes":1099511627776,"max_decoded_bytes":268435456,"media_types":["image/png","image/webp"]},"name":"image","type":{"asset":"image"}},{"name":"width","type":"int"},{"name":"height","type":"int"},{"name":"seed","type":"int"},{"name":"prompt","type":"str"}]}"#;

/// Standard video `result` schema with `video`, `width`, `height`, `fps`, `frame_count`, `seed`, `prompt`.
pub const VIDEO_RESULT_JSON: &str = r#"{"fields":[{"asset_bound":{"max_bytes":1099511627776,"media_types":["video/mp4"]},"name":"video","type":{"asset":"video"}},{"name":"width","type":"int"},{"name":"height","type":"int"},{"name":"fps","type":"float"},{"name":"frame_count","type":"int"},{"name":"seed","type":"int"},{"name":"prompt","type":"str"}]}"#;

/// Standard video `result` schema with `video` and optional `warnings`.
pub const VIDEO_WARNINGS_OPT_RESULT_JSON: &str = r#"{"fields":[{"asset_bound":{"max_bytes":1099511627776,"media_types":["video/mp4"]},"name":"video","type":{"asset":"video"}},{"name":"warnings","type":{"list":"str"},"wire":"optional"}]}"#;

/// Standard retired-fields list refusing only legacy `instructions`.
pub const RETIRED_INSTRUCTIONS: &[RetiredFieldSpec] = &[RetiredFieldSpec {
    name: "instructions",
    reason: "The `instructions` field is retired; use `prompt` instead.",
}];

/// Standard retired-fields list refusing legacy `instructions` and `keep_unchanged`.
pub const RETIRED_INSTRUCTIONS_KEEP_UNCHANGED: &[RetiredFieldSpec] = &[
    RetiredFieldSpec {
        name: "instructions",
        reason: "The `instructions` field is retired; use `prompt` instead.",
    },
    RetiredFieldSpec {
        name: "keep_unchanged",
        reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.",
    },
];

/// Shared natural-visual prompt rewriter rules for modern flow-matching image models.
pub const NATURAL_VISUAL_RULES: &str = "You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.\nWhen reference images are attached, cite EVERY attached image naturally as `image 1`, `image 2`, ... (NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions.\nNever add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.";

/// Shared natural-visual image-editing prompt rewriter rules for modern flow-matching image models.
pub const NATURAL_VISUAL_EDIT_RULES: &str = "You are an image-editing prompt writer for modern flow-matching and diffusion image models (FLUX.2, FLUX.2-Klein, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite a crisp, direct, concise single-paragraph editing instruction (typically 1-3 tight sentences — never bloated prose or a multi-paragraph scene essay):\n1. Cite EVERY attached image naturally as `image 1`, `image 2`, ... (with `image 1` as the edited target; NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. Lead directly with the requested edit in concrete visual terms (target element, new material/color/action, lighting integration) and briefly state what remains unchanged (subject identity, pose, framing, untouched background and lighting).\n2. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt.\n3. For text edits, quote the new text verbatim without echoing the replaced old wording as present in the image. Focus strictly on the requested edit and what to preserve — NEVER invent extraneous scene clutter, unrequested clothing/outfits, accessories, unrequested props, unsolicited signage, unsolicited text labels/captions, or empty buzzwords ('8k', 'masterpiece').\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished result explicitly in the requested medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the source image’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text.";

/// Standard GGML quantization exclusion globs shared across catalog recipes (mirrors
/// `tensorfs_tools::quantize::GGML_DEFAULT_EXCLUDES`).
pub const GGML_DEFAULT_EXCLUDES: &[&str] = &[
    "*visual.*",
    "*vision_tower.*",
    "*vision_model.*",
    "*multi_modal_projector.*",
    "*mm_projector.*",
    "*embed_vision.*",
    "*embed_audio.*",
    "*mlp.gate.weight",
    "*shared_expert_gate.weight",
    "*block_sparse_moe.gate.weight",
];

/// Extended GGML quantization exclusion globs for hybrid linear-attention / SSM models
/// (`GGML_DEFAULT_EXCLUDES` plus `linear_attn.out_proj` and `ssm_out`).
pub const GGML_SSM_DEFAULT_EXCLUDES: &[&str] = &[
    "*visual.*",
    "*vision_tower.*",
    "*vision_model.*",
    "*multi_modal_projector.*",
    "*mm_projector.*",
    "*embed_vision.*",
    "*embed_audio.*",
    "*mlp.gate.weight",
    "*shared_expert_gate.weight",
    "*block_sparse_moe.gate.weight",
    "*linear_attn.out_proj.weight",
    "*ssm_out.weight",
];

/// Canonical bidirectional mapping of the 5 historical family-slug spelling pairs between
/// `cozy-model-catalog` runtime family slugs (`ModelSpec::family`) and `tensorfs-tools`
/// Hub/checkpoint family names (`families/*.json`).
pub const FAMILY_SLUG_ALIASES: &[(&str, &str)] = &[
    ("flux2", "flux-2"),
    ("flux3-klein", "flux-3-klein"),
    ("krea2", "krea-2"),
    ("ltx25", "ltx-2-5"),
    ("moss-image", "moss"),
];

/// Map a catalog or runtime family slug to its canonical TensorFS / Hub family slug.
pub fn canonical_tensorfs_family(slug: &str) -> &str {
    for &(catalog, tensorfs) in FAMILY_SLUG_ALIASES {
        if slug == catalog {
            return tensorfs;
        }
    }
    slug
}

/// Map a TensorFS / Hub family slug to its canonical `cozy-model-catalog` runtime family slug.
pub fn canonical_catalog_family(slug: &str) -> &str {
    for &(catalog, tensorfs) in FAMILY_SLUG_ALIASES {
        if slug == tensorfs {
            return catalog;
        }
    }
    slug
}

/// Whether two family slugs refer to the same canonical model family across catalog and TensorFS.
pub fn same_family_slug(a: &str, b: &str) -> bool {
    canonical_tensorfs_family(a).eq_ignore_ascii_case(canonical_tensorfs_family(b))
}
