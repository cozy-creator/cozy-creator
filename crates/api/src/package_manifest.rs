//! Canonical `cozy.package/1` package manifest schema (`xs-247`, `xs-251`, `xs-253`, `cr-356`).
//!
//! Owner decision (2026-12-16):
//! - Adopt `cozy.package/1` with Cargo + Wasm Component Model (`wkg`/OCI/Zed/Spin) conventions:
//!   - Immutable canonical SemVer versions (`release`);
//!   - Versioned WIT host world (`cozy:plugin@0.2.0`) inspected from `wasm32-wasip2` components;
//!   - Content-addressed media-typed release blobs (`manifest.json`, optional `module.wasm`,
//!     optional Sigstore attestation, optional custom GPU kernel bundles);
//!   - Author `cozy.toml` compiled to deterministic `manifest.json` with lockfile/digest pinning
//!     for cross-package `calls`.
//! - Hard-cut Python packages: no wheels, wheelsets, sdists, `pyproject.toml`, or `uv.lock`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::custom_kernels::CustomKernelBundle;

/// Canonical manifest schema/format identifier for `cozy.package/1`.
pub const FORMAT: &str = "cozy.package/1";

/// Canonical versioned WIT host world implemented by `cozy-wasm-host` (`cozy:plugin@0.2.0`).
pub const WIT_HOST_WORLD: &str = "cozy:plugin@0.2.0";

/// Canonical media type for `manifest.json` release blobs.
pub const MEDIA_TYPE_MANIFEST: &str = "application/vnd.cozy.package.manifest.v1+json";

/// Canonical OCI/Wasm media type for `module.wasm` component blobs.
pub const MEDIA_TYPE_WASM: &str = "application/wasm";

/// Canonical media type for Sigstore attestation bundles (`module.sigstore.json`).
pub const MEDIA_TYPE_ATTESTATION: &str = "application/vnd.dev.sigstore.bundle+json";

/// Canonical media type for data-only custom GPU kernel bundles (`kernels/*`).
pub const MEDIA_TYPE_KERNEL_BUNDLE: &str = "application/vnd.cozy.package.kernel-bundle.v1+octet-stream";

/// Maximum permitted `manifest.json` size (1 MiB).
pub const MAX_MANIFEST_BYTES: usize = 1024 * 1024;

/// Maximum permitted `module.wasm` size (32 MiB).
pub const MAX_MODULE_BYTES: usize = 32 * 1024 * 1024;

/// Known placeholders permitted inside [`LabelRule::r#as`] templates (`xs-253`).
pub const VALID_LABEL_PLACEHOLDERS: &[&str] = &["n", "i", "ordinal", "name", "description"];

/// Content-addressed, media-typed blob belonging to a committed `cozy.package/1` release.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseBlob {
    /// Release-relative path (`manifest.json`, `module.wasm`, `module.sigstore.json`, `kernels/<sha256>.<fmt>`).
    pub path: String,
    /// Content digest (`sha256:<64-hex>`).
    pub digest: String,
    /// Exact byte length.
    pub length: u64,
    /// IANA / OCI media type (`application/wasm`, `application/vnd.cozy.package.manifest.v1+json`, ...).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub media_type: String,
    /// Optional presigned download URL (present in download plans, absent in stored cards).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// WebAssembly component module descriptor declared by a `.wasm` package manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleArtifact {
    /// Lowercase 64-hex SHA-256 digest of `module.wasm` (optional `sha256:` prefix tolerated on read).
    pub sha256: String,
    /// Exact byte length of `module.wasm` (`<= 32 MiB`).
    pub length: u64,
    /// Versioned WIT host world required by this component (default `"cozy:plugin@0.2.0"`).
    #[serde(default = "default_wit_world")]
    pub world: String,
    /// Blob media type (default `"application/wasm"`).
    #[serde(default = "default_wasm_media_type")]
    pub media_type: String,
    /// Optional Sigstore attestation path (`"module.sigstore.json"`) or digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attestation: Option<String>,
}

fn default_wit_world() -> String {
    WIT_HOST_WORLD.to_owned()
}

fn default_wasm_media_type() -> String {
    MEDIA_TYPE_WASM.to_owned()
}

impl ModuleArtifact {
    /// Normalized lowercase 64-hex SHA-256 digest.
    pub fn normalized_sha256(&self) -> Result<String, String> {
        let trimmed = self.sha256.trim();
        let hex = trimmed
            .strip_prefix("sha256:")
            .unwrap_or(trimmed)
            .to_ascii_lowercase();
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid module sha256 digest: {:?}", self.sha256));
        }
        Ok(hex)
    }
}

/// Implementation kind declared by a `cozy.package/1` manifest:
/// either a first-party model `family` built into `cozy`, or a sandboxed `.wasm` component module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackageKind {
    /// First-party model app built into `cozy` (`cozy-runtime`), manifest-only release.
    Builtin { family: String },
    /// Sandboxed `wasm32-wasip2` component package implementing `cozy:plugin@0.2.0`.
    Wasm {
        module: ModuleArtifact,
        kernels: Vec<CustomKernelBundle>,
    },
}

/// One conditional reference-label rendering rule on a prompt field (`xs-253`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelRule {
    /// Optional CEL boolean condition over `request`, `references`, and `ref` (`n`, `i`, `role`, `kind`, `name`, `description`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
    /// Label template supporting `{n}`, `{i}`, `{ordinal}`, `{name}`, `{description}`.
    #[serde(rename = "as")]
    pub template: String,
    /// When `true`, apply `.` -> ` ` dot-to-space normalization to `{name}` (Krea 2, MOSS, FIBO 2).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub normalize_dots: bool,
}

impl LabelRule {
    /// Convenience constructor for an unconditional label rule.
    pub fn always(template: impl Into<String>) -> Self {
        Self {
            when: None,
            template: template.into(),
            normalize_dots: false,
        }
    }

    /// Validate that every `{...}` placeholder in `self.template` is in [`VALID_LABEL_PLACEHOLDERS`].
    pub fn validate_placeholders(&self) -> Result<(), String> {
        let mut rest = self.template.as_str();
        while let Some(open) = rest.find('{') {
            let after = &rest[open + 1..];
            let Some(close) = after.find('}') else {
                return Err(format!(
                    "unclosed placeholder in label template {:?}",
                    self.template
                ));
            };
            let key = &after[..close];
            if !VALID_LABEL_PLACEHOLDERS.contains(&key) {
                return Err(format!(
                    "unknown label placeholder {{{key}}} in {:?} (expected one of: {})",
                    self.template,
                    VALID_LABEL_PLACEHOLDERS.join(", ")
                ));
            }
            rest = &after[close + 1..];
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}

/// Prompt field specification (`xs-253`): accepted reference kinds, max count, edit-target promotion,
/// and ordered label rules rendered once in Calcifer's binder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSpec {
    /// Media kinds accepted as prompt mentions (`["image"]`, `["audio", "image", "video"]`, ...).
    #[serde(default)]
    pub kinds: Vec<String>,
    /// Minimum number of bound media references required (e.g. `1` for `orbit/orbit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<usize>,
    /// Maximum number of bound references kept; overflow references are dropped with one warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<usize>,
    /// Promote `<edit:...>` (`role == "edit"`) to slot 0 before numbering and `max` truncation.
    #[serde(default = "default_true")]
    pub promote_edit_to_front: bool,
    /// Whether this prompt field supports instruction-based `<edit:...>` in-place editing (`true` by default;
    /// models like base SDXL set `false` to refuse `<edit:name>` loudly).
    #[serde(default = "default_true")]
    pub supports_edit: bool,
    /// Default `.` -> ` ` dot-to-space normalization for `{name}` when a rule doesn't override it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub normalize_dots: bool,
    /// Ordered label rules; the first rule whose `when` holds (or is absent) formats the mention.
    /// Empty defaults to keeping `<{name}>` (stripped of `edit:` prefix).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<LabelRule>,
}

impl Default for PromptSpec {
    fn default() -> Self {
        Self {
            kinds: Vec::new(),
            min: None,
            max: None,
            promote_edit_to_front: true,
            supports_edit: true,
            normalize_dots: false,
            labels: Vec::new(),
        }
    }
}

impl PromptSpec {
    /// Construct a minimal prompt spec accepting `kinds` with default settings.
    pub fn from_kinds(kinds: Vec<String>) -> Self {
        Self {
            kinds,
            ..Self::default()
        }
    }

    /// Accepted media kinds slice.
    pub fn kinds(&self) -> &[String] {
        &self.kinds
    }

    /// Whether this prompt spec renders references as `{description}` (e.g. SDXL visual-traits).
    pub fn renders_description(&self) -> bool {
        self.labels
            .iter()
            .any(|rule| rule.template.contains("{description}"))
    }

    /// Whether this prompt spec preserves angle-bracket Cozy mentions (`<{name}>`).
    pub fn preserves_angle_mentions(&self) -> bool {
        self.labels
            .iter()
            .any(|rule| rule.template.trim() == "<{name}>")
    }

    /// Return a user-facing validation error if `count` is below `self.min`.
    pub fn min_references_error(&self, path: &str, count: usize) -> Option<String> {
        let min = self.min.filter(|&m| m > 0)?;
        if count >= min {
            return None;
        }
        let kinds = if self.kinds.is_empty() {
            "media".to_owned()
        } else {
            self.kinds.join("/")
        };
        let noun = if min == 1 { "reference" } else { "references" };
        Some(format!("{path} requires at least {min} {kinds} {noun}, got {count}"))
    }

    /// Validate all label rule templates and min/max reference bounds on this prompt spec.
    pub fn validate(&self) -> Result<(), String> {
        if let (Some(min), Some(max)) = (self.min, self.max)
            && min > max
        {
            return Err(format!("prompt min references ({min}) exceeds max ({max})"));
        }
        for rule in &self.labels {
            rule.validate_placeholders()?;
        }
        Ok(())
    }

    /// Render a single matched [`LabelRule`] for the reference at 0-based index `idx`.
    pub fn render_rule(
        &self,
        rule: &LabelRule,
        idx: usize,
        name: &str,
        description: &str,
    ) -> String {
        let normalize = rule.normalize_dots || self.normalize_dots;
        let rendered_name = if normalize {
            name.replace('.', " ")
        } else {
            name.to_owned()
        };
        let n = (idx + 1).to_string();
        let i = idx.to_string();
        let ordinal = ordinal_word(idx).map_or_else(|| n.clone(), str::to_owned);
        let desc = description.trim();

        let mut out = String::with_capacity(rule.template.len() + rendered_name.len());
        let mut rest = rule.template.as_str();
        while let Some(open) = rest.find('{') {
            out.push_str(&rest[..open]);
            let after = &rest[open + 1..];
            if let Some(close) = after.find('}') {
                match &after[..close] {
                    "n" => out.push_str(&n),
                    "i" => out.push_str(&i),
                    "ordinal" => out.push_str(&ordinal),
                    "name" => out.push_str(&rendered_name),
                    "description" => out.push_str(desc),
                    other => {
                        out.push('{');
                        out.push_str(other);
                        out.push('}');
                    }
                }
                rest = &after[close + 1..];
            } else {
                out.push('{');
                rest = after;
            }
        }
        out.push_str(rest);
        out
    }
}

/// English ordinal word for 0-based indices `0..10` (`"first"` .. `"tenth"`).
pub fn ordinal_word(idx: usize) -> Option<&'static str> {
    match idx {
        0 => Some("first"),
        1 => Some("second"),
        2 => Some("third"),
        3 => Some("fourth"),
        4 => Some("fifth"),
        5 => Some("sixth"),
        6 => Some("seventh"),
        7 => Some("eighth"),
        8 => Some("ninth"),
        9 => Some("tenth"),
        _ => None,
    }
}

/// Rewriter output format for a prompting profile (`xs-251`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptOutput {
    #[default]
    Text,
    Json,
}

/// Sampling & thinking parameters for the prompt rewriter (`xs-251`, preserving `top_p`, `top_k`, `thinking`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewriterSampling {
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_temperature: Option<f32>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
}

fn default_temperature() -> f32 {
    0.45
}

// Owner decision (2026-12-18): Keep `thinking=false` (`max_tokens=1024`) as the default for
// Qwen-4 prompt enhancement.
fn default_max_tokens() -> u32 {
    1024
}

impl Default for RewriterSampling {
    fn default() -> Self {
        Self {
            temperature: default_temperature(),
            edit_temperature: None,
            max_tokens: default_max_tokens(),
            edit_max_tokens: None,
            top_p: None,
            top_k: None,
            thinking: None,
        }
    }
}

/// Optional recommended inference defaults projected into `GET /v1/guides` (`LineageGuide`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RecommendedDefaults {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megapixels: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aspect_ratios: Vec<String>,
}

/// Owned `cozy.package/1` counterpart of [`cozy_plugin_spec::JsonRequiredFieldSpec`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRequiredField {
    pub field: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remove_alias: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_array_object: Option<(String, String)>,
}

impl From<&cozy_plugin_spec::JsonRequiredFieldSpec> for JsonRequiredField {
    fn from(spec: &cozy_plugin_spec::JsonRequiredFieldSpec) -> Self {
        Self {
            field: spec.field.to_owned(),
            remove_alias: spec.remove_alias.map(str::to_owned),
            fallback_keys: spec.fallback_keys.iter().map(|s| (*s).to_owned()).collect(),
            fallback_array_object: spec
                .fallback_array_object
                .map(|(a, b)| (a.to_owned(), b.to_owned())),
        }
    }
}

/// Owned `cozy.package/1` counterpart of [`cozy_plugin_spec::JsonPromptSchemaSpec`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonPromptSchema {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub key_order: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drop_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub children: BTreeMap<String, JsonPromptSchema>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrap_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrap_trigger_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_field: Option<JsonRequiredField>,
}

impl From<&cozy_plugin_spec::JsonPromptSchemaSpec> for JsonPromptSchema {
    fn from(spec: &cozy_plugin_spec::JsonPromptSchemaSpec) -> Self {
        Self {
            key_order: spec.key_order.iter().map(|s| (*s).to_owned()).collect(),
            drop_keys: spec.drop_keys.iter().map(|s| (*s).to_owned()).collect(),
            children: spec
                .children
                .iter()
                .map(|&(k, child)| (k.to_owned(), Self::from(child)))
                .collect(),
            wrap_key: spec.wrap_key.map(str::to_owned),
            wrap_trigger_key: spec.wrap_trigger_key.map(str::to_owned),
            required_field: spec.required_field.as_ref().map(JsonRequiredField::from),
        }
    }
}

/// Owned `cozy.package/1` user-turn formatting rule for a native prompt rewriter.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NativeUserFormatConfig {
    #[default]
    Default,
    PlainDraft,
    Template {
        template: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default_aspect_ratio: Option<String>,
    },
    OptionalAspectPrefix {
        prefix: String,
        sep: String,
    },
    MediaHeaderPrefix {
        item_template: String,
    },
    ReferenceAspectRatiosPrefix {
        header: String,
        item_template: String,
        separator: String,
        body_template: String,
    },
}

impl From<cozy_plugin_spec::NativeUserFormat> for NativeUserFormatConfig {
    fn from(spec: cozy_plugin_spec::NativeUserFormat) -> Self {
        match spec {
            cozy_plugin_spec::NativeUserFormat::Default => Self::Default,
            cozy_plugin_spec::NativeUserFormat::PlainDraft => Self::PlainDraft,
            cozy_plugin_spec::NativeUserFormat::Template {
                template,
                default_aspect_ratio,
            } => Self::Template {
                template: template.to_owned(),
                default_aspect_ratio: default_aspect_ratio.map(str::to_owned),
            },
            cozy_plugin_spec::NativeUserFormat::OptionalAspectPrefix { prefix, sep } => {
                Self::OptionalAspectPrefix {
                    prefix: prefix.to_owned(),
                    sep: sep.to_owned(),
                }
            }
            cozy_plugin_spec::NativeUserFormat::MediaHeaderPrefix { item_template } => {
                Self::MediaHeaderPrefix {
                    item_template: item_template.to_owned(),
                }
            }
            cozy_plugin_spec::NativeUserFormat::ReferenceAspectRatiosPrefix {
                header,
                item_template,
                separator,
                body_template,
            } => Self::ReferenceAspectRatiosPrefix {
                header: header.to_owned(),
                item_template: item_template.to_owned(),
                separator: separator.to_owned(),
                body_template: body_template.to_owned(),
            },
        }
    }
}

/// Owned `cozy.package/1` response unwrapper strategy for a native prompt rewriter.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NativeOutputUnwrapConfig {
    #[default]
    None,
    JsonField {
        keys: Vec<String>,
    },
    StripTagPairs {
        open: String,
        close: String,
    },
    LastJsonObject {
        prompt_keys: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        aspect_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ratio_follow_key: Option<String>,
    },
}

impl From<cozy_plugin_spec::NativeOutputUnwrapSpec> for NativeOutputUnwrapConfig {
    fn from(spec: cozy_plugin_spec::NativeOutputUnwrapSpec) -> Self {
        match spec {
            cozy_plugin_spec::NativeOutputUnwrapSpec::None => Self::None,
            cozy_plugin_spec::NativeOutputUnwrapSpec::JsonField(keys) => Self::JsonField {
                keys: keys.iter().map(|s| (*s).to_owned()).collect(),
            },
            cozy_plugin_spec::NativeOutputUnwrapSpec::StripTagPairs { open, close } => {
                Self::StripTagPairs {
                    open: open.to_owned(),
                    close: close.to_owned(),
                }
            }
            cozy_plugin_spec::NativeOutputUnwrapSpec::LastJsonObject {
                prompt_keys,
                aspect_key,
                ratio_follow_key,
            } => Self::LastJsonObject {
                prompt_keys: prompt_keys.iter().map(|s| (*s).to_owned()).collect(),
                aspect_key: aspect_key.map(str::to_owned),
                ratio_follow_key: ratio_follow_key.map(str::to_owned),
            },
        }
    }
}

fn default_native_target() -> String {
    "qwen3.5/ask".to_owned()
}

/// Owned `cozy.package/1` counterpart of [`cozy_plugin_spec::NativeRewriterSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeRewriterConfig {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    #[serde(default = "default_native_target")]
    pub target: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub t2i_slots: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub i2i_slots: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_slot: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded_entrypoints: Vec<String>,
    #[serde(default)]
    pub mention_style: cozy_plugin_spec::NativeMentionStyle,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t2i_brief_system: Option<String>,
    /// `None` inherits the compiled default system prompt; `Some("")` uses the checkpoint's embedded prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_t2i: Option<String>,
    /// `None` inherits the compiled default system prompt; `Some("")` uses the checkpoint's embedded prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_i2i: Option<String>,
    #[serde(default)]
    pub user_t2i: NativeUserFormatConfig,
    #[serde(default)]
    pub user_i2i: NativeUserFormatConfig,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_temperature: Option<f32>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    #[serde(default)]
    pub supports_negative: bool,
    #[serde(default)]
    pub unwrap: NativeOutputUnwrapConfig,
}

impl NativeRewriterConfig {
    /// Whether this native rewriter applies to `entrypoint` (not listed in `excluded_entrypoints`).
    pub fn applies_to_entrypoint(&self, entrypoint: &str) -> bool {
        !self
            .excluded_entrypoints
            .iter()
            .any(|e| e.eq_ignore_ascii_case(entrypoint))
    }

    /// Ordered candidate slot leaf names for checkpoint resolution in text-only vs image-conditioned mode.
    pub fn slots_for(&self, has_images: bool) -> &[String] {
        if has_images && !self.i2i_slots.is_empty() {
            &self.i2i_slots
        } else {
            &self.t2i_slots
        }
    }

    /// Deduplicated candidate slots (`lora_slot` first, then `t2i_slots`, then `i2i_slots`).
    pub fn candidate_slots(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for slot in self
            .lora_slot
            .as_deref()
            .into_iter()
            .chain(self.t2i_slots.iter().map(String::as_str))
            .chain(self.i2i_slots.iter().map(String::as_str))
        {
            if !out.contains(&slot) {
                out.push(slot);
            }
        }
        out
    }

    /// Whether a callable exposing slots satisfying `has_slot` qualifies for this native rewriter.
    pub fn matches_slots<F: Fn(&str) -> bool>(&self, has_slot: F) -> bool {
        if let Some(lora) = self.lora_slot.as_deref() {
            has_slot(lora)
        } else {
            self.t2i_slots
                .iter()
                .chain(self.i2i_slots.iter())
                .any(|slot| has_slot(slot))
        }
    }
}

impl From<&cozy_plugin_spec::NativeRewriterSpec> for NativeRewriterConfig {
    fn from(spec: &cozy_plugin_spec::NativeRewriterSpec) -> Self {
        Self {
            label: spec.label.to_owned(),
            description: spec.description.to_owned(),
            target: if spec.target.is_empty() {
                default_native_target()
            } else {
                spec.target.to_owned()
            },
            t2i_slots: spec.t2i_slots.iter().map(|s| (*s).to_owned()).collect(),
            i2i_slots: spec.i2i_slots.iter().map(|s| (*s).to_owned()).collect(),
            lora_slot: spec.lora_slot.map(str::to_owned),
            excluded_entrypoints: spec
                .excluded_entrypoints
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            mention_style: spec.mention_style,
            t2i_brief_system: spec.t2i_brief_system.map(str::to_owned),
            system_t2i: match spec.system_t2i {
                cozy_plugin_spec::NativeSystemPrompt::Default => None,
                cozy_plugin_spec::NativeSystemPrompt::Static(s) => Some(s.to_owned()),
            },
            system_i2i: match spec.system_i2i {
                cozy_plugin_spec::NativeSystemPrompt::Default => None,
                cozy_plugin_spec::NativeSystemPrompt::Static(s) => Some(s.to_owned()),
            },
            user_t2i: NativeUserFormatConfig::from(spec.user_t2i),
            user_i2i: NativeUserFormatConfig::from(spec.user_i2i),
            temperature: spec.temperature,
            edit_temperature: spec.edit_temperature,
            max_tokens: spec.max_tokens,
            edit_max_tokens: spec.edit_max_tokens,
            top_p: spec.top_p,
            top_k: spec.top_k,
            presence_penalty: spec.presence_penalty,
            edit_presence_penalty: spec.edit_presence_penalty,
            thinking: spec.thinking,
            stop: spec.stop.iter().map(|s| (*s).to_owned()).collect(),
            supports_negative: spec.supports_negative,
            unwrap: NativeOutputUnwrapConfig::from(spec.unwrap),
        }
    }
}

/// One dialect prompting profile inside a package manifest (`xs-251`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PromptDialectProfile {
    /// Stable profile / lineage identifier (e.g. `"flux-2"`, `"sdxl:pony-v6"`, `"minimax-h3"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// Human-readable UI badge label (e.g. `"Qwen-Image 2.1 (Reference)"`, `"SDXL (Pony v6)"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// Optional stable profile id used when `<edit:...>` edit mode is active (e.g. `"qwen-image-2-edit"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_id: Option<String>,
    /// Optional human-readable UI badge label used when `<edit:...>` edit mode is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_label: Option<String>,
    /// Canonical prompt dialect (`"natural"`, `"json"`, `"danbooru"`, `"pony"`, `"six_section"`, `"cinematic"`).
    #[serde(default = "default_dialect")]
    pub dialect: String,
    /// Concise summary for `GET /v1/guides` & `cozy explain --guide`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Capabilities advertised by this lineage (`t2i`, `edit`, `ref`, `typography`, `t2v`, `i2v`, `ref2v`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    /// Style affinities read by the router (`realistic`, `anime`, `illustration`, `cinematic`, ...).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub styles: Vec<String>,
    /// Verbatim upstream prompting rules for generation / default mode.
    #[serde(default)]
    pub rules: String,
    /// Optional verbatim upstream prompting rules for in-place editing (`<edit:...>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_rules: Option<String>,
    /// Optional reference template appended when `<asset>` mentions are present (e.g. MiniMax-H3 6-section Ref2VA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_template: Option<String>,
    /// Optional pure T2V template appended when no `<asset>` mentions are present (e.g. MiniMax-H3 T2VA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t2v_template: Option<String>,
    /// Output format (`text` or `json`).
    #[serde(default)]
    pub output: PromptOutput,
    /// Optional compact structured JSON schema hint for `GET /v1/guides`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema_hint: Option<String>,
    /// Whether this dialect accepts a separate `negative_prompt` input.
    #[serde(default)]
    pub supports_negative_prompt: bool,
    /// Recommended baseline negative prompt when `supports_negative_prompt` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_negative_prompt: Option<String>,
    /// Common anti-patterns to avoid for this dialect.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid: Vec<String>,
    /// Rewriter sampling settings (`temperature`, `max_tokens`, `top_p`, `top_k`, `thinking`).
    #[serde(default)]
    pub rewriter: RewriterSampling,
    /// Optional recommended inference defaults for `GET /v1/guides`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended: Option<RecommendedDefaults>,
    /// Optional in-runtime prompt upsampler system prompts keyed by mode (`t2i`, `i2i`, `t2v`, `i2v`, ...).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub upsampler: BTreeMap<String, String>,
    /// Whether references expand to visual traits/tags with no `<...>` labels (single-block output).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub visual_traits_only: bool,
    /// Whether attaching any image reference switches from T2I to the edit profile.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub edit_mode_on_image_refs: bool,
    /// Whether auto-aspect-ratio suggestion is embedded as a top-level JSON `"aspect_ratio"` field.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub suggest_aspect_ratio_in_json: bool,
    /// Optional checkpoint-variant guidance appended when a photorealistic checkpoint is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub photoreal_variant_note: Option<String>,
    /// Optional checkpoint-variant guidance appended when a stylized checkpoint is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stylized_variant_note: Option<String>,
    /// Extra dialect-specific mandatory hard rules appended to the compiled system prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_hard_rules: Vec<String>,
    /// Declarative canonical JSON output post-processing schema for generation mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<JsonPromptSchema>,
    /// Declarative canonical JSON output post-processing schema for edit mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_json_schema: Option<JsonPromptSchema>,
    /// Optional declarative native prompt rewriter specification (`cr-405` Wave 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_rewriter: Option<NativeRewriterConfig>,
}

fn default_dialect() -> String {
    "natural".to_owned()
}

/// Named set of prompting profiles keyed by dialect (must contain `"default"`).
pub type PromptProfileSet = BTreeMap<String, PromptDialectProfile>;

/// Canonical `cozy.package/1` manifest document.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PackageManifest {
    /// Schema/format identifier (`"cozy.package/1"`).
    #[serde(default = "default_format")]
    pub format: String,
    /// Canonical Hub package path (`"_/flux-2"`, `"acme/my-tool"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub package: String,
    /// Canonical immutable SemVer version (`"0.14.0"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub release: String,
    /// Minimum compatible `cozy` SemVer requirement (e.g. `">=0.29.0"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cozy: Option<String>,
    /// First-party model family served by `cozy-runtime` (mutually exclusive with `module`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// Sandboxed `.wasm` component module descriptor (mutually exclusive with `family`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<ModuleArtifact>,
    /// Optional custom GPU kernel bundles (`.wasm` modules only); non-empty implies isolated GPU worker.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernels: Vec<CustomKernelBundle>,
    /// One-line human-readable package summary.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    /// Declared functions.
    #[serde(default)]
    pub functions: Vec<Value>,
    /// Named prompting profile sets keyed by set name -> dialect (`"default"` required).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub prompting: BTreeMap<String, PromptProfileSet>,
    /// Plain-text Markdown prompting style guide (`PROMPT_GUIDE.md`) for Qwen-4 prompt enhancement
    /// (`cl-1454`); TensorHub release cards may override the built-in guide here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_guide: Option<String>,
    /// Quantization recipes as data for `cozy model quantize`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recipes: Vec<Value>,
    /// Package-wide retired fields that fail loudly with explicit refusal messages (Owner Rule #2).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub retired_fields: BTreeMap<String, String>,
}

fn default_format() -> String {
    FORMAT.to_owned()
}

impl PackageManifest {
    /// Parse a JSON value into a [`PackageManifest`].
    pub fn from_value(doc: &Value) -> Result<Self, String> {
        serde_json::from_value(doc.clone()).map_err(|e| format!("invalid cozy.package/1 manifest: {e}"))
    }

    /// Return the implementation kind (`Builtin` family vs `Wasm` component), enforcing mutual exclusion.
    pub fn kind(&self) -> Result<PackageKind, String> {
        match (self.family.as_deref().map(str::trim).filter(|s| !s.is_empty()), &self.module) {
            (Some(family), None) => {
                if !self.kernels.is_empty() {
                    return Err(format!(
                        "builtin family package {family:?} cannot declare custom GPU kernel bundles"
                    ));
                }
                Ok(PackageKind::Builtin {
                    family: family.to_owned(),
                })
            }
            (None, Some(module)) => Ok(PackageKind::Wasm {
                module: module.clone(),
                kernels: self.kernels.clone(),
            }),
            (Some(_), Some(_)) => Err(
                "manifest must declare either `family` or `module`, never both".into(),
            ),
            (None, None) => Err(
                "manifest must declare either a builtin `family` or a `.wasm` `module`".into(),
            ),
        }
    }

    /// Run static manifest checks (format, canonical SemVer, implementation kind, `retired_fields`
    /// non-overlap, prompt label placeholders, prompting sets, kernel bundles, and pinned call digests).
    ///
    /// CEL expression validation for `needs`, `estimate`, and `labels[].when` lives in `crates/needs`.
    pub fn validate_static(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if self.format != FORMAT {
            errors.push(format!(
                "unsupported manifest format {:?} (expected {FORMAT:?})",
                self.format
            ));
        }
        if !self.package.is_empty() {
            let valid_pkg = self
                .package
                .split_once('/')
                .is_some_and(|(org, name)| !org.is_empty() && !name.is_empty() && !name.contains('/'));
            if !valid_pkg {
                errors.push(format!(
                    "package {:?} must have canonical `org/name` form",
                    self.package
                ));
            }
        }
        if !self.release.is_empty() {
            if let Err(err) = semver::Version::parse(&self.release) {
                errors.push(format!(
                    "release {:?} is not a valid canonical SemVer version: {err}",
                    self.release
                ));
            }
        }
        if let Some(cozy_req) = &self.cozy {
            if let Err(err) = semver::VersionReq::parse(cozy_req) {
                errors.push(format!(
                    "cozy version requirement {cozy_req:?} is invalid SemVerReq: {err}"
                ));
            }
        }
        match self.kind() {
            Ok(PackageKind::Wasm { module, kernels }) => {
                if let Err(e) = module.normalized_sha256() {
                    errors.push(e);
                }
                if module.length == 0 || module.length as usize > MAX_MODULE_BYTES {
                    errors.push(format!(
                        "module.length ({}) must be in 1..={MAX_MODULE_BYTES}",
                        module.length
                    ));
                }
                let valid_world = module.world == WIT_HOST_WORLD
                    || (module.world.starts_with("cozy:plugin/")
                        && module.world.ends_with("@0.2.0"));
                if !valid_world {
                    errors.push(format!(
                        "module.world {:?} must target the versioned `cozy:plugin@0.2.0` WIT world (e.g. {WIT_HOST_WORLD:?})",
                        module.world
                    ));
                }
                for (i, bundle) in kernels.iter().enumerate() {
                    if let Err(e) = bundle.validate() {
                        errors.push(format!("kernels[{i}]: {e}"));
                    }
                }
            }
            Ok(PackageKind::Builtin { .. }) => {}
            Err(e) => errors.push(e),
        }

        for (set_name, dialects) in &self.prompting {
            if !dialects.contains_key("default") {
                errors.push(format!(
                    "prompting set {set_name:?} must declare a `default` dialect"
                ));
            }
            for (dialect_name, profile) in dialects {
                if profile.rules.trim().is_empty() {
                    errors.push(format!(
                        "prompting.{set_name}.{dialect_name}.rules must not be empty"
                    ));
                }
                if let Some(top_p) = profile.rewriter.top_p
                    && !(0.0 < top_p && top_p <= 1.0)
                {
                    errors.push(format!(
                        "prompting.{set_name}.{dialect_name}.rewriter.top_p ({top_p}) must be in (0, 1]"
                    ));
                }
            }
        }

        for raw in &self.functions {
            let func = match crate::interface::normalized_function(raw) {
                Ok(func) => func,
                Err(why) => {
                    errors.push(why);
                    continue;
                }
            };
            let fn_name = func["name"].as_str().unwrap_or("<unnamed>");
            let field_list = func["request"]["fields"].as_array();

            let mut declared_names = std::collections::HashSet::new();
            if let Some(fields) = field_list {
                for f in fields {
                    let field_name = f.get("name").and_then(Value::as_str).unwrap_or("<unnamed>");
                    if let Some(name) = f.get("name").and_then(Value::as_str) {
                        declared_names.insert(name.to_owned());
                    }
                    if f.get("required").is_some() {
                        errors.push(format!(
                            "function {fn_name:?} field {field_name:?}: invalid key \"required\"; use \"wire\": \"required\" | \"optional\" | \"omissible\""
                        ));
                    }
                    if let Some(wire_val) = f.get("wire").filter(|v| !v.is_null()) {
                        match wire_val.as_str() {
                            Some("required" | "optional" | "omissible") => {}
                            Some(other) => errors.push(format!(
                                "function {fn_name:?} field {field_name:?}: unknown wire mode {other:?} (expected \"required\", \"optional\", or \"omissible\")"
                            )),
                            None => errors.push(format!(
                                "function {fn_name:?} field {field_name:?}: \"wire\" must be a string"
                            )),
                        }
                    }
                    if let Some(ty) = f.get("type") {
                        validate_field_type_in_json(fn_name, field_name, ty, &mut errors);
                    }
                }
            }
            if let Some(res_fields) = func
                .get("result")
                .and_then(|r| r.get("fields"))
                .and_then(Value::as_array)
            {
                for f in res_fields {
                    let field_name = f.get("name").and_then(Value::as_str).unwrap_or("<unnamed>");
                    if let Some(ty) = f.get("type") {
                        validate_field_type_in_json(fn_name, field_name, ty, &mut errors);
                    }
                }
            }
            if let Some(raw_hash) = func.get("schema_hash").filter(|v| !v.is_null()) {
                match raw_hash.as_str().and_then(crate::registry::normalize_schema_hash) {
                    Some(_) => {}
                    None => errors.push(format!(
                        "function {fn_name:?}: invalid schema_hash {raw_hash} (expected non-zero 16-hex string)"
                    )),
                }
            }

            // Check package-level and function-level `retired_fields` never overlap declared fields.
            for (retired_key, msg) in &self.retired_fields {
                if msg.trim().is_empty() {
                    errors.push(format!(
                        "retired_fields.{retired_key} must provide a non-empty refusal message"
                    ));
                }
                if declared_names.contains(retired_key) {
                    errors.push(format!(
                        "function {fn_name:?} declares field {retired_key:?} which is also listed in retired_fields"
                    ));
                }
            }
            if let Some(fn_retired) = func.get("retired_fields").and_then(Value::as_object) {
                for (retired_key, msg) in fn_retired {
                    if msg.as_str().is_none_or(|s| s.trim().is_empty()) {
                        errors.push(format!(
                            "function {fn_name:?} retired_fields.{retired_key} must be a non-empty string"
                        ));
                    }
                    if declared_names.contains(retired_key) {
                        errors.push(format!(
                            "function {fn_name:?} declares field {retired_key:?} which is also listed in retired_fields"
                        ));
                    }
                }
            }

            // Validate named prompting profile set exists.
            if let Some(prompt_set) = func.get("prompting").and_then(Value::as_str) {
                if !self.prompting.contains_key(prompt_set) {
                    errors.push(format!(
                        "function {fn_name:?} references unknown prompting set {prompt_set:?}"
                    ));
                }
            }

            // Validate optional pinned call digests.
            if let Some(calls) = func.get("calls").and_then(Value::as_array) {
                for (idx, call) in calls.iter().enumerate() {
                    if let Some(digest) = call.get("digest").and_then(Value::as_str) {
                        let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
                        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                            errors.push(format!(
                                "function {fn_name:?} calls[{idx}].digest ({digest:?}) must be sha256:<64-hex>"
                            ));
                        }
                    }
                }
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Strict Hub publish validation matching TensorHub's `packagemanifest` rules (CL-4):
    /// rejects retired/unknown top-level keys, retired function `invocable` keys, missing
    /// `package`/`release`, and invalid or duplicate function identifiers (`^[A-Za-z_][A-Za-z0-9_]{0,127}$`).
    pub fn validate_for_publish(doc: &Value) -> Result<(), Vec<String>> {
        const ALLOWED_TOP_LEVEL: &[&str] = &[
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
            "prompt_guide",
            "recipes",
            "retired_fields",
        ];
        const RETIRED_TOP_LEVEL: &[&str] = &[
            "application",
            "entrypoints",
            "schema",
            "custom_kernel_bundles",
            "uses_custom_gpu_kernels",
            "python",
            "runtime_build",
            "sdk",
            "sdk_fallback",
            "dependencies",
            "callees",
            "closures",
        ];

        let mut errors = Vec::new();
        let Some(obj) = doc.as_object() else {
            return Err(vec!["manifest must be a JSON object".into()]);
        };
        for key in obj.keys() {
            if RETIRED_TOP_LEVEL.contains(&key.as_str()) {
                errors.push(format!("retired manifest key {key:?}"));
            } else if !ALLOWED_TOP_LEVEL.contains(&key.as_str()) {
                errors.push(format!("unknown manifest key {key:?}"));
            }
        }
        if obj
            .get("package")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
        {
            errors.push("manifest must declare `package` in canonical `org/name` form".into());
        }
        if obj
            .get("release")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
        {
            errors.push("manifest must declare a canonical SemVer `release`".into());
        }
        if let Some(functions) = obj.get("functions").and_then(Value::as_array) {
            let mut seen = std::collections::HashSet::new();
            for (idx, func) in functions.iter().enumerate() {
                let Some(fobj) = func.as_object() else {
                    errors.push(format!("functions[{idx}] must be a JSON object"));
                    continue;
                };
                if fobj.contains_key("invocable") {
                    errors.push(format!(
                        "functions[{idx}]: retired manifest key \"invocable\""
                    ));
                }
                match fobj.get("name").and_then(Value::as_str) {
                    Some(name) if is_valid_function_ident(name) => {
                        if !seen.insert(name.to_owned()) {
                            errors.push(format!("duplicate function name {name:?}"));
                        }
                    }
                    Some(name) => errors.push(format!(
                        "functions[{idx}]: invalid function name {name:?} (must match ^[A-Za-z_][A-Za-z0-9_]{{0,127}}$)"
                    )),
                    None => errors.push(format!("functions[{idx}]: missing string `name`")),
                }
            }
        }
        match Self::from_value(doc) {
            Ok(parsed) => {
                if let Err(static_errs) = parsed.validate_static() {
                    errors.extend(static_errs);
                }
            }
            Err(e) => errors.push(e),
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// Whether `name` matches the Hub's canonical function identifier grammar (`^[A-Za-z_][A-Za-z0-9_]{0,127}$`).
pub fn is_valid_function_ident(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn validate_field_type_in_json(
    fn_name: &str,
    field_name: &str,
    ty: &Value,
    errors: &mut Vec<String>,
) {
    match ty {
        Value::String(s) => {
            if !crate::interface::is_valid_primitive_type(s) {
                let hint = match s.as_str() {
                    "string" => " (use \"str\")",
                    "integer" => " (use \"int\")",
                    "number" => " (use \"float\")",
                    "boolean" => " (use \"bool\")",
                    _ => " (expected one of: \"str\", \"int\", \"float\", \"bool\", \"null\", \"any\", \"json\")",
                };
                errors.push(format!(
                    "function {fn_name:?} field {field_name:?}: unknown primitive type {s:?}{hint}"
                ));
            }
        }
        Value::Object(obj) => {
            let before = errors.len();
            if let Some(prompt_val) = obj.get("prompt") {
                if let Some(spec_obj) = prompt_val.as_object() {
                    match serde_json::from_value::<PromptSpec>(Value::Object(spec_obj.clone())) {
                        Ok(spec) => {
                            if let Err(err) = spec.validate() {
                                errors.push(format!("function {fn_name:?}: {err}"));
                            }
                        }
                        Err(err) => errors.push(format!(
                            "function {fn_name:?}: invalid prompt spec: {err}"
                        )),
                    }
                }
            }
            if let Some(branches) = obj.get("union").and_then(Value::as_array) {
                for b in branches {
                    validate_field_type_in_json(fn_name, field_name, b, errors);
                }
            }
            if let Some(item) = obj.get("list") {
                validate_field_type_in_json(fn_name, field_name, item, errors);
            }
            if let Some(map_obj) = obj.get("map") {
                match map_obj.as_object().and_then(|m| m.get("value")) {
                    Some(map_val) => {
                        validate_field_type_in_json(fn_name, field_name, map_val, errors);
                    }
                    None => errors.push(format!(
                        "function {fn_name:?} field {field_name:?}: \"map\" type must be an object containing a \"value\" type"
                    )),
                }
            }
            if let Some(fields) = obj.get("fields").and_then(Value::as_array) {
                for f in fields {
                    let sub_name = f.get("name").and_then(Value::as_str).unwrap_or("<unnamed>");
                    if let Some(ft) = f.get("type") {
                        validate_field_type_in_json(
                            fn_name,
                            &format!("{field_name}.{sub_name}"),
                            ft,
                            errors,
                        );
                    }
                }
            }
            if let Some(pickup_fields) = obj
                .get("pickup")
                .and_then(|p| p.get("fields"))
                .and_then(Value::as_array)
            {
                for f in pickup_fields {
                    let sub_name = f.get("name").and_then(Value::as_str).unwrap_or("<unnamed>");
                    if let Some(ft) = f.get("type") {
                        validate_field_type_in_json(
                            fn_name,
                            &format!("{field_name}.{sub_name}"),
                            ft,
                            errors,
                        );
                    }
                }
            }
            if errors.len() == before && crate::interface::Type::read(ty) == crate::interface::Type::Unknown {
                errors.push(format!(
                    "function {fn_name:?} field {field_name:?}: unrecognized field type object {ty}"
                ));
            }
        }
        other => {
            errors.push(format!(
                "function {fn_name:?} field {field_name:?}: invalid field type {other} (expected canonical primitive string or type object)"
            ));
        }
    }
}

/// Deterministically serialize any JSON document with recursively sorted object keys
/// (used by `cozy package build` so `manifest.json` bytes and digest are reproducible).
pub fn canonical_json(value: &Value) -> String {
    let sorted = sort_json_value(value);
    serde_json::to_string_pretty(&sorted).expect("canonical JSON serializes") + "\n"
}

fn sort_json_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            let mut out = Map::with_capacity(entries.len());
            for (k, v) in entries {
                out.insert(k.clone(), sort_json_value(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

/// Extract prompting profile sets from a raw manifest JSON document (`cozy.package/1`).
pub fn extract_prompting(document: &Value) -> BTreeMap<String, PromptProfileSet> {
    document
        .get("prompting")
        .and_then(|v| serde_json::from_value::<BTreeMap<String, PromptProfileSet>>(v.clone()).ok())
        .unwrap_or_default()
}

/// Verify that `current_version` (e.g. `env!("CARGO_PKG_VERSION")`, possibly carrying `-dev`
/// or `-rc.N` prerelease metadata on RC branches) satisfies a manifest's `cozy` SemVer requirement
/// (e.g. `">=0.29.0"`).
pub fn check_cozy_compat(req_str: &str, current_version: &str) -> Result<(), String> {
    let trimmed = req_str.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let req = semver::VersionReq::parse(trimmed)
        .map_err(|e| format!("invalid `cozy` version requirement {trimmed:?}: {e}"))?;
    let cur_raw = current_version.trim().trim_start_matches('v');
    let parsed = semver::Version::parse(cur_raw)
        .map_err(|e| format!("invalid cozy runtime version {current_version:?}: {e}"))?;
    let effective = semver::Version::new(parsed.major, parsed.minor, parsed.patch);
    if !req.matches(&effective) {
        return Err(format!(
            "package requires cozy {trimmed}, but this machine runs cozy {current_version}"
        ));
    }
    Ok(())
}

/// Resolve a dialect name from Hub checkpoint tags (explicit `dialect:<name>` / `dialect-<name>`,
/// `lineage:<pkg>:<dialect>`, or canonical Hub dialect tags `"illustrious"` / `"pony"` / `"noobai"`
/// ONLY — zero checkpoint slug heuristics, `xs-251`).
pub fn dialect_from_tags(tags: &[String]) -> Option<String> {
    for tag in tags {
        let lower = tag.trim().to_ascii_lowercase();
        if let Some(rest) = lower
            .strip_prefix("dialect:")
            .or_else(|| lower.strip_prefix("dialect-"))
        {
            let cleaned = rest.trim();
            if !cleaned.is_empty() {
                return Some(cleaned.to_owned());
            }
        }
    }
    for tag in tags {
        let lower = tag.trim().to_ascii_lowercase();
        if let Some(rest) = lower
            .strip_prefix("lineage:")
            .or_else(|| lower.strip_prefix("lineage-"))
        {
            if let Some((_, sub)) = rest.split_once(':') {
                let cleaned = sub.trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_owned());
                }
            }
        }
    }
    for tag in tags {
        match tag.trim().to_ascii_lowercase().as_str() {
            "illustrious" | "illustriousxl" | "illustrious-xl" => {
                return Some("illustrious".to_owned());
            }
            "noobai" | "noobai-xl" => {
                return Some("noobai".to_owned());
            }
            "pony" | "pony-xl" => {
                return Some("pony".to_owned());
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn manifest_round_trip_and_static_checks() {
        let doc = json!({
            "format": "cozy.package/1",
            "package": "_/flux-2",
            "release": "0.14.0",
            "cozy": ">=0.29.0",
            "family": "flux2",
            "summary": "FLUX.2 Klein text-to-image and reference editing",
            "functions": [{
                "name": "generate",
                "fields": [
                    {
                        "name": "prompt",
                        "type": {
                            "prompt": {
                                "kinds": ["image"],
                                "max": 10,
                                "labels": [{"as": "image {n}"}]
                            }
                        }
                    }
                ],
                "retired_fields": {
                    "keep_unchanged": "Use <edit:name> in your prompt instead of keep_unchanged."
                },
                "prompting": "image"
            }],
            "prompting": {
                "image": {
                    "default": {
                        "id": "flux-2",
                        "label": "Natural Visual",
                        "dialect": "natural",
                        "rules": "Write crisp prose.",
                        "edit_rules": "Write direct edit prose.",
                        "output": "text",
                        "rewriter": {
                            "temperature": 0.45,
                            "max_tokens": 768,
                            "top_p": 0.9,
                            "top_k": 40,
                            "thinking": false
                        }
                    }
                }
            }
        });

        let parsed = PackageManifest::from_value(&doc).expect("manifest parses");
        assert_eq!(parsed.format, FORMAT);
        assert_eq!(parsed.release, "0.14.0");
        assert!(parsed.validate_static().is_ok());

        let rewriter = &parsed.prompting["image"]["default"].rewriter;
        assert_eq!(rewriter.top_p, Some(0.9));
        assert_eq!(rewriter.top_k, Some(40));
        assert_eq!(rewriter.thinking, Some(false));

        // Deterministic canonical JSON output
        let a = canonical_json(&doc);
        let b = canonical_json(&serde_json::from_str(&a).unwrap());
        assert_eq!(a, b);
    }

    #[test]
    fn static_checks_reject_retired_overlap_bad_placeholder_and_bad_semver() {
        let bad = json!({
            "format": "cozy.package/1",
            "package": "_/bad-pkg",
            "release": "not-semver",
            "family": "flux2",
            "module": {
                "sha256": "a".repeat(64),
                "length": 1024,
                "world": "cozy:plugin@0.2.0"
            },
            "functions": [{
                "name": "generate",
                "fields": [
                    {
                        "name": "prompt",
                        "type": {
                            "prompt": {
                                "kinds": ["image"],
                                "labels": [{"as": "image {bogus}"}]
                            }
                        }
                    },
                    {"name": "keep_unchanged", "type": "bool"}
                ],
                "retired_fields": {
                    "keep_unchanged": "Retired."
                },
                "prompting": "missing_set"
            }]
        });
        let parsed = PackageManifest::from_value(&bad).unwrap();
        let errs = parsed.validate_static().unwrap_err();
        assert!(errs.iter().any(|e| e.contains("SemVer")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("never both")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("{bogus}")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("retired_fields")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("missing_set")), "{errs:?}");
    }

    #[test]
    fn label_rendering_supports_all_placeholders_and_dot_normalization() {
        let spec = PromptSpec {
            kinds: vec!["image".into()],
            min: None,
            max: Some(4),
            promote_edit_to_front: true,
            supports_edit: true,
            normalize_dots: false,
            labels: vec![
                LabelRule {
                    when: Some("size(references) == 1".into()),
                    template: "{name}".into(),
                    normalize_dots: true,
                },
                LabelRule::always("<image_{n}>"),
            ],
        };
        assert_eq!(spec.render_rule(&spec.labels[0], 0, "kyogre.2", ""), "kyogre 2");
        assert_eq!(spec.render_rule(&spec.labels[1], 1, "hero", ""), "<image_2>");

        let ord_rule = LabelRule::always("the {ordinal} image ({i})");
        assert_eq!(spec.render_rule(&ord_rule, 2, "x", ""), "the third image (2)");
    }

    // Legacy `project_legacy_interface` / `LEGACY_INTERFACE_FORMAT` projection test removed in
    // `cr-405` Wave 3 (Owner decision 2026-12-18: hard-cut `cozy.package.interface/1` projection).
    #[test]
    fn builtin_manifests_emit_canonical_package_v1_with_declarative_prompting() {
        for pkg in ["_/flux-2", "_/qwen-image-2", "_/fibo-2", "_/hunyuan-image-3", "_/ideogram-4-6"] {
            let builtin = crate::builtins::find(pkg).expect(pkg);
            let native = builtin.interface_value();
            assert_eq!(native["format"], FORMAT);
            assert!(native["functions"].is_array());
            assert!(native.get("entrypoints").is_none());
            let parsed = PackageManifest::from_value(&native).expect("manifest parses");
            assert!(parsed.validate_static().is_ok());
            let iface = crate::interface::Interface::parse(&native)
                .expect("cozy.package/1 manifest parses into Interface");
            assert!(!iface.callables.is_empty(), "{pkg}: callables must be non-empty");
        }
    }

    #[test]
    fn static_checks_reject_unknown_primitive_types_and_legacy_required_key() {
        let bad = json!({
            "format": "cozy.package/1",
            "package": "acme/bad-types",
            "release": "0.1.0",
            "module": {
                "sha256": "a".repeat(64),
                "length": 64,
                "world": "cozy:plugin@0.2.0"
            },
            "functions": [{
                "name": "run",
                "request": {
                    "fields": [
                        { "name": "a", "type": "string", "required": true },
                        { "name": "b", "type": "integer" },
                        { "name": "c", "type": "number" },
                        { "name": "d", "type": "boolean" },
                        { "name": "e", "type": { "list": "string" } },
                        { "name": "f", "type": { "map": {} } }
                    ]
                },
                "result": {
                    "fields": [
                        { "name": "out", "type": "number" }
                    ]
                }
            }]
        });
        let errs = PackageManifest::validate_for_publish(&bad).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("field \"a\"") && e.contains("\"string\"") && e.contains("\"str\"")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("field \"a\"") && e.contains("\"required\"")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("field \"b\"") && e.contains("\"integer\"") && e.contains("\"int\"")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("field \"c\"") && e.contains("\"number\"") && e.contains("\"float\"")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("field \"d\"") && e.contains("\"boolean\"") && e.contains("\"bool\"")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("field \"e\"") && e.contains("\"string\"")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("field \"f\"") && e.contains("\"map\"")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("field \"out\"") && e.contains("\"number\"")), "{errs:?}");
    }

    #[test]
    fn all_builtin_manifests_pass_strict_static_validation_without_type_unknown() {
        use crate::interface::{Interface, Type};

        fn assert_no_unknown(pkg: &str, fn_name: &str, field_name: &str, ty: &Type) {
            match ty {
                Type::Unknown => panic!("{pkg}.{fn_name} field {field_name:?} degraded to Type::Unknown"),
                Type::Union { branches, .. } => {
                    for b in branches {
                        assert_no_unknown(pkg, fn_name, field_name, b);
                    }
                }
                Type::List(inner) | Type::Map(inner) => {
                    assert_no_unknown(pkg, fn_name, field_name, inner);
                }
                Type::Struct(s) | Type::Pickup(s) | Type::Media { extras: s, .. } => {
                    for f in &s.fields {
                        assert_no_unknown(pkg, fn_name, &format!("{field_name}.{}", f.name), &f.ty);
                    }
                }
                _ => {}
            }
        }

        for builtin in crate::builtins::all() {
            let doc = builtin.interface_value();
            PackageManifest::validate_for_publish(&doc).unwrap_or_else(|errs| {
                panic!("built-in {} failed strict publish/static validation: {errs:?}", builtin.package)
            });
            let iface = Interface::parse(&doc).unwrap_or_else(|e| {
                panic!("built-in {} failed Interface::parse: {e}", builtin.package)
            });
            assert!(
                iface.unavailable.is_empty(),
                "built-in {} has unavailable callables: {:?}",
                builtin.package,
                iface.unavailable
            );
            for callable in &iface.callables {
                for f in &callable.request.fields {
                    assert_no_unknown(builtin.package, &callable.name, &f.name, &f.ty);
                }
                for f in &callable.result.fields {
                    assert_no_unknown(builtin.package, &callable.name, &f.name, &f.ty);
                }
            }
        }
    }
}
