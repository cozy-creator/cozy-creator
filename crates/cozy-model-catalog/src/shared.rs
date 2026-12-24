//! Shared typed input structs and constants reused across built-in model modules.

use cozy_plugin_spec::{ModelInputs, SlotKind, SlotSpec, WeightsOutputSpec};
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

/// Standard manifest [`WeightsOutputSpec`] for a quantized lane output.
pub const fn weights_output(output_id: &'static str) -> WeightsOutputSpec {
    WeightsOutputSpec {
        output_id,
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    }
}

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

/// Standard `{"input":"model"}` result schema for `quantize` entrypoints.
pub const MODEL_RESULT_JSON: &str = r#"{"input":"model"}"#;

/// Standard `{"fields":[{"name":"texts","type":{"list":"str"}}]}` result schema for VLM `ask`/`caption`.
pub const TEXTS_RESULT_JSON: &str = r#"{"fields":[{"name":"texts","type":{"list":"str"}}]}"#;

/// Standard `{"fields":[{"name":"text","type":"str"}]}` result schema for VLM `write`/`caption`.
pub const TEXT_RESULT_JSON: &str = r#"{"fields":[{"name":"text","type":"str"}]}"#;

/// Standard image `result` schema with `image`, `width`, `height`, `seed`, `prompt`.
pub const IMAGE_RESULT_JSON: &str = r#"{"fields":[{"asset_bound":{"max_bytes":1099511627776,"max_decoded_bytes":268435456,"media_types":["image/png","image/webp"]},"name":"image","type":{"asset":"image"}},{"name":"width","type":"int"},{"name":"height","type":"int"},{"name":"seed","type":"int"},{"name":"prompt","type":"str"}]}"#;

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
