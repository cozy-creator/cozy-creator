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

/// Legacy interface format still accepted when reading previously cached release cards.
pub const LEGACY_INTERFACE_FORMAT: &str = "cozy.package.interface/1";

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
    /// First-party model app built into `cozy` (`cozy-runtime` or `cozy-llama`), manifest-only release.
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
    /// Maximum number of bound references kept; overflow references are dropped with one warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<usize>,
    /// Promote `<edit:...>` (`role == "edit"`) to slot 0 before numbering and `max` truncation.
    #[serde(default = "default_true")]
    pub promote_edit_to_front: bool,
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
            max: None,
            promote_edit_to_front: true,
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

    /// Validate all label rule templates on this prompt spec.
    pub fn validate(&self) -> Result<(), String> {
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
    /// First-party model family served by `cozy-runtime` / `cozy-llama` (mutually exclusive with `module`).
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

        for func in &self.functions {
            let fn_name = func["name"].as_str().unwrap_or("<unnamed>");
            let field_list = func
                .get("fields")
                .and_then(Value::as_array)
                .or_else(|| func.get("request").and_then(|r| r.get("fields")).and_then(Value::as_array));

            let mut declared_names = std::collections::HashSet::new();
            if let Some(fields) = field_list {
                for f in fields {
                    if let Some(name) = f.get("name").and_then(Value::as_str) {
                        declared_names.insert(name.to_owned());
                    }
                    if let Some(ty) = f.get("type") {
                        validate_prompt_types_in_json(fn_name, ty, &mut errors);
                    }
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

fn validate_prompt_types_in_json(fn_name: &str, ty: &Value, errors: &mut Vec<String>) {
    let Some(obj) = ty.as_object() else {
        return;
    };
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
            validate_prompt_types_in_json(fn_name, b, errors);
        }
    }
    if let Some(item) = obj.get("list") {
        validate_prompt_types_in_json(fn_name, item, errors);
    }
    if let Some(fields) = obj.get("fields").and_then(Value::as_array) {
        for f in fields {
            if let Some(ft) = f.get("type") {
                validate_prompt_types_in_json(fn_name, ft, errors);
            }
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
            max: Some(4),
            promote_edit_to_front: true,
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

    #[test]
    fn project_legacy_interface_produces_valid_v1_entrypoints_for_old_pods() {
        for pkg in ["_/flux-2", "_/qwen-image-2", "_/fibo-2", "_/hunyuan-image-3"] {
            let builtin = crate::builtins::find(pkg).expect(pkg);
            let native = builtin.interface_value();
            assert_eq!(native["format"], FORMAT);

            let projected = project_legacy_interface(&native, Some(builtin.application));
            assert_eq!(projected["format"], LEGACY_INTERFACE_FORMAT);
            assert!(
                projected["entrypoints"].is_array(),
                "{pkg}: legacy projection must emit entrypoints[]"
            );
            assert!(
                projected["application"].as_str().is_some_and(|s| !s.is_empty()),
                "{pkg}: legacy projection must emit application"
            );
            for ep in projected["entrypoints"].as_array().unwrap() {
                if let Some(models) = ep.get("models").and_then(Value::as_array) {
                    for slot in models {
                        let path = slot["path"].as_str().unwrap_or_default();
                        assert!(
                            path.contains(".models."),
                            "{pkg}: legacy slot must carry <fn>.models.<slot> path, got {slot}"
                        );
                    }
                }
                if let Some(fields) = ep.pointer("/request/fields").and_then(Value::as_array) {
                    for field in fields {
                        if let Some(prompt) = field.pointer("/type/prompt") {
                            assert!(
                                prompt.is_array(),
                                "{pkg}: legacy prompt field type must be array of kinds, got {prompt}"
                            );
                        }
                    }
                }
            }
            // Modern parser must also accept the projected legacy interface cleanly.
            let iface = crate::interface::Interface::parse(&projected)
                .expect("projected legacy interface must parse");
            assert!(!iface.callables.is_empty(), "{pkg}: callables must be non-empty");
        }

        // Card-bytes helper rewrites cozy.package/1 cards and leaves legacy cards alone.
        let flux = crate::builtins::find("_/flux-2").unwrap();
        let card_bytes = serde_json::to_vec(&json!({
            "interface": flux.interface_value(),
            "digest": ""
        }))
        .unwrap();
        let rewritten = project_legacy_card_bytes(&card_bytes, Some(flux.application))
            .expect("cozy.package/1 card must be projected");
        let rewritten_doc: Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(rewritten_doc["interface"]["format"], LEGACY_INTERFACE_FORMAT);
        assert!(
            project_legacy_card_bytes(&rewritten, Some(flux.application)).is_none(),
            "already-legacy card must not be rewritten again"
        );
    }
}

/// Project a `cozy.package/1` manifest into a `cozy.package.interface/1` document compatible with
/// pre-`xs-247` Engine pods (which require `"format": "cozy.package.interface/1"`, `"entrypoints"`,
/// `"path": "<fn>.models.<slot>"`, and array-typed `"prompt": ["image", ...]`).
pub fn project_legacy_interface(manifest: &Value, fallback_application: Option<&str>) -> Value {
    let fmt = manifest.get("format").and_then(Value::as_str).unwrap_or_default();
    if fmt.starts_with("cozy.package.interface/")
        && manifest.get("entrypoints").is_some_and(Value::is_array)
    {
        return manifest.clone();
    }
    let Some(mut obj) = manifest.as_object().cloned() else {
        return manifest.clone();
    };
    obj.insert("format".into(), Value::String(LEGACY_INTERFACE_FORMAT.into()));
    let has_app = obj
        .get("application")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    if !has_app
        && let Some(app) = fallback_application.map(str::trim).filter(|s| !s.is_empty())
    {
        obj.insert("application".into(), Value::String(app.to_owned()));
    }
    let raw_entries = obj
        .get("functions")
        .or_else(|| obj.get("entrypoints"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let entrypoints: Vec<Value> = raw_entries
        .into_iter()
        .map(project_legacy_entrypoint)
        .collect();
    obj.insert("entrypoints".into(), Value::Array(entrypoints));
    Value::Object(obj)
}

/// Project a staged install card JSON blob (`{"interface": ..., "digest": ...}`) to legacy
/// `cozy.package.interface/1` when its embedded `interface` uses `cozy.package/1`.
/// Returns `None` if no projection is needed.
pub fn project_legacy_card_bytes(
    card_bytes: &[u8],
    fallback_application: Option<&str>,
) -> Option<Vec<u8>> {
    let mut doc: Value = serde_json::from_slice(card_bytes).ok()?;
    let iface = doc.get("interface")?;
    if iface.get("format").and_then(Value::as_str) != Some(FORMAT) {
        return None;
    }
    let projected = project_legacy_interface(iface, fallback_application);
    doc.as_object_mut()?.insert("interface".into(), projected);
    serde_json::to_vec(&doc).ok()
}

fn project_legacy_entrypoint(mut entry: Value) -> Value {
    let Some(obj) = entry.as_object_mut() else {
        return entry;
    };
    let fn_name = obj
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if let Some(models) = obj.get_mut("models").and_then(Value::as_array_mut) {
        for slot in models {
            project_legacy_model_slot(slot, &fn_name);
        }
    }
    if let Some(calls) = obj.get_mut("calls").and_then(Value::as_array_mut) {
        for call in calls {
            let call_fn = call
                .get("function")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if let Some(models) = call.get_mut("models").and_then(Value::as_array_mut) {
                for slot in models {
                    project_legacy_model_slot(slot, &call_fn);
                }
            }
        }
    }
    if let Some(request) = obj.get_mut("request") {
        project_legacy_struct(request);
    }
    if let Some(result) = obj.get_mut("result") {
        project_legacy_struct(result);
    }
    entry
}

fn project_legacy_model_slot(slot: &mut Value, fn_name: &str) {
    let Some(obj) = slot.as_object_mut() else {
        return;
    };
    let has_path = obj
        .get("path")
        .and_then(Value::as_str)
        .is_some_and(|s| s.contains(".models."));
    if !has_path
        && let Some(short) = obj
            .get("slot")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        && !fn_name.is_empty()
    {
        obj.insert("path".into(), Value::String(format!("{fn_name}.models.{short}")));
    }
}

fn project_legacy_struct(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    if let Some(fields) = obj.get_mut("fields").and_then(Value::as_array_mut) {
        for field in fields {
            if let Some(ty) = field.get_mut("type") {
                project_legacy_type(ty);
            }
        }
    }
}

fn project_legacy_type(ty: &mut Value) {
    let Some(obj) = ty.as_object_mut() else {
        return;
    };
    if let Some(prompt) = obj.get_mut("prompt")
        && let Some(prompt_obj) = prompt.as_object()
    {
        let kinds = prompt_obj
            .get("kinds")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        *prompt = Value::Array(kinds);
        return;
    }
    if let Some(branches) = obj.get_mut("union").and_then(Value::as_array_mut) {
        for branch in branches {
            project_legacy_type(branch);
        }
    }
    if let Some(item) = obj.get_mut("list") {
        project_legacy_type(item);
    }
    if let Some(map_val) = obj.get_mut("map").and_then(|m| m.get_mut("value")) {
        project_legacy_type(map_val);
    }
    if obj.contains_key("fields") {
        project_legacy_struct(ty);
    }
}
