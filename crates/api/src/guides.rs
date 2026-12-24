//! Official Cozy Prompting Guides derived directly from `cozy.package/1` package manifests (`xs-251`).
//!
//! There is ONE source of prompting rules: each package's `cozy.package/1` manifest (`prompting`
//! profile sets keyed by dialect, with `"default"` required). `GET /v1/guides` on the Hub is a
//! projection of each package's newest release, and offline `registry()` / `find()` /
//! `resolve_profile_for_tool()` project the exact same shape from Cozy's embedded first-party
//! `cozy.package/1` manifests (or a loaded release card's `Interface`).
//!
//! Dialects are selected exclusively via explicit `dialect:<name>` / `dialect-<name>` /
//! `lineage:<id>` tags — zero fragile checkpoint-name slug heuristics.

use std::{collections::BTreeMap, sync::OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    builtins,
    calcifer::{
        hub::{ModelExpert, ModelExpertPrompting, ModelExpertRecommended},
        node,
    },
    canonical_prompt::resolve_prompt_guide,
    interface::Interface,
    package_manifest::{PromptDialectProfile, dialect_from_tags},
};

/// Canonical `cozy.package/1` schema identifier served by TensorHub `GET /v1/guides` and offline projections.
pub const PACKAGE_GUIDES_SCHEMA: &str = "cozy.package.guides/1";

static REGISTRY: OnceLock<LineageGuideRegistry> = OnceLock::new();

fn default_registry_version() -> u32 {
    1
}

/// Versioned top-level document returned by `GET /v1/guides` and offline manifest projections.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineageGuideRegistry {
    pub schema: String,
    #[serde(default = "default_registry_version")]
    pub version: u32,
    #[serde(default)]
    pub guides: Vec<LineageGuide>,
}

/// One package's prompting rules projected by `v0.50.0+` TensorHub `GET /v1/guides` (`cozy.package.guides/1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackageGuideRow {
    pub package: String,
    #[serde(default)]
    pub release: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub prompting: Value,
    #[serde(default)]
    pub updated_at: String,
}

/// Top-level `cozy.package.guides/1` payload served by `v0.50.0+` TensorHub `GET /v1/guides`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackageGuidesResponse {
    pub schema: String,
    #[serde(default)]
    pub guides: Vec<PackageGuideRow>,
}

/// Official Cozy prompting guide projected from one package manifest dialect (`xs-251`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineageGuide {
    /// Canonical lineage identifier (`qwen-image-2`, `sdxl:pony-v6`, `minimax-h3`, etc.).
    pub lineage: String,
    /// Underlying model family slug (`sdxl`, `flux-2`, `flux-3-klein`, `minimax-h3`, etc.).
    pub family: String,
    /// Concise human-readable summary of what this lineage excels at.
    pub summary: String,
    /// Supported capabilities (`t2i`, `edit`, `ref`, `typography`, `t2v`, `i2v`, `ref2v`, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    /// Representative style affinities (`realistic`, `anime`, `illustration`, `cinematic`, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub styles: Vec<String>,
    /// Authoritative prompting rules, dialect, negative prompt baseline, and anti-patterns.
    pub prompting: LineagePrompting,
    /// Suggested inference defaults for this lineage.
    pub recommended: LineageRecommended,
}

/// Prompting conventions and rules for a [`LineageGuide`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineagePrompting {
    /// Canonical prompt dialect (`natural`, `json`, `danbooru`, `pony`, `six_section`, `cinematic`).
    pub dialect: String,
    /// Authoritative prompting instructions from the package's `cozy.package/1` manifest.
    pub rules: String,
    /// Whether this lineage accepts a separate `negative_prompt` field.
    pub supports_negative_prompt: bool,
    /// Recommended baseline negative prompt when `supports_negative_prompt` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_negative_prompt: Option<String>,
    /// Common anti-patterns to avoid for this lineage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid: Vec<String>,
    /// Optional compact structured JSON schema hint (e.g. for `ideogram-4-6` and `fibo-2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema_hint: Option<String>,
}

/// Suggested inference defaults for a [`LineageGuide`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LineageRecommended {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megapixels: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aspect_ratios: Vec<String>,
}

impl LineageGuide {
    /// Projects this official lineage guide into a [`ModelExpert`] payload for catalog/tool views.
    pub fn to_model_expert(&self) -> ModelExpert {
        let recommended = (self.recommended.cfg.is_some()
            || self.recommended.steps.is_some()
            || self.recommended.megapixels.is_some()
            || !self.recommended.aspect_ratios.is_empty())
        .then(|| ModelExpertRecommended {
            cfg: self.recommended.cfg,
            steps: self.recommended.steps,
            megapixels: self.recommended.megapixels,
            aspect_ratios: self.recommended.aspect_ratios.clone(),
        });
        ModelExpert {
            summary: Some(self.summary.clone()),
            capabilities: self.capabilities.clone(),
            styles: self.styles.clone(),
            prompting: Some(ModelExpertPrompting {
                dialect: Some(self.prompting.dialect.clone()),
                rules: Some(self.prompting.rules.clone()),
                supports_negative_prompt: Some(self.prompting.supports_negative_prompt),
                default_negative_prompt: self.prompting.default_negative_prompt.clone(),
                avoid: self.prompting.avoid.clone(),
            }),
            recommended,
        }
    }
}

/// Project every prompting dialect from a single parsed `cozy.package/1` [`Interface`] into [`LineageGuide`] rows.
pub fn guides_from_interface(package: &str, summary: &str, iface: &Interface) -> Vec<LineageGuide> {
    guides_from_prompting(package, summary, &iface.prompting)
}

/// Project a `cozy.package/1` `prompting` map (`set_name -> dialect_key -> profile`) into [`LineageGuide`] rows.
pub fn guides_from_prompting(
    package: &str,
    summary: &str,
    prompting: &BTreeMap<String, BTreeMap<String, PromptDialectProfile>>,
) -> Vec<LineageGuide> {
    let family_slug = canonical_package_slug(package);
    let mut guides = Vec::new();
    for dialects in prompting.values() {
        for (dialect_key, profile) in dialects {
            guides.push(guide_from_dialect(&family_slug, summary, dialect_key, profile));
        }
    }
    guides
}

fn guide_from_dialect(
    family_slug: &str,
    summary: &str,
    dialect_key: &str,
    profile: &PromptDialectProfile,
) -> LineageGuide {
    let lineage = lineage_id_for_dialect(family_slug, dialect_key);
    let recommended = profile
        .recommended
        .as_ref()
        .map(|r| LineageRecommended {
            cfg: r.cfg,
            steps: r.steps,
            megapixels: r.megapixels,
            aspect_ratios: r.aspect_ratios.clone(),
        })
        .unwrap_or_default();
    LineageGuide {
        lineage,
        family: family_slug.to_owned(),
        summary: profile
            .summary
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| summary.to_owned()),
        capabilities: profile.capabilities.clone(),
        styles: profile.styles.clone(),
        prompting: LineagePrompting {
            dialect: profile.dialect.clone(),
            rules: profile.rules.clone(),
            supports_negative_prompt: profile.supports_negative_prompt,
            default_negative_prompt: profile.default_negative_prompt.clone(),
            avoid: profile.avoid.clone(),
            json_schema_hint: profile.json_schema_hint.clone(),
        },
        recommended,
    }
}

fn guides_from_prompting_value(package: &str, summary: &str, raw: &Value) -> Vec<LineageGuide> {
    if let Ok(nested) =
        serde_json::from_value::<BTreeMap<String, BTreeMap<String, PromptDialectProfile>>>(raw.clone())
    {
        return guides_from_prompting(package, summary, &nested);
    }
    if let Ok(flat) = serde_json::from_value::<BTreeMap<String, PromptDialectProfile>>(raw.clone()) {
        let family_slug = canonical_package_slug(package);
        return flat
            .iter()
            .map(|(dialect_key, profile)| guide_from_dialect(&family_slug, summary, dialect_key, profile))
            .collect();
    }
    Vec::new()
}

impl LineageGuideRegistry {
    /// Parse a Hub `GET /v1/guides` JSON payload (`schema: "cozy.package.guides/1"`), projecting
    /// every package's `prompting` profiles into [`LineageGuide`] rows.
    pub fn from_hub_json(value: Value) -> Result<Self, String> {
        let schema = value
            .get("schema")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if schema == PACKAGE_GUIDES_SCHEMA {
            let parsed: PackageGuidesResponse =
                serde_json::from_value(value).map_err(|e| e.to_string())?;
            let mut guides = Vec::new();
            for row in &parsed.guides {
                guides.extend(guides_from_prompting_value(
                    &row.package,
                    &row.summary,
                    &row.prompting,
                ));
            }
            return Ok(Self {
                schema: parsed.schema,
                version: 1,
                guides,
            });
        }
        Err(format!("unsupported /v1/guides schema {schema:?}"))
    }
}

/// Derive the `package` query parameter for `v0.50.0+` `GET /v1/guides?package=...` from a
/// lineage or package query (e.g. `"sdxl:pony-v6"` -> `"_/sdxl"`, `"flux-3-klein"` -> `"_/flux.3-klein"`).
pub fn package_query_for_lineage(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains('/') {
        return trimmed.to_ascii_lowercase();
    }
    let canonical = canonical_lineage_id(trimmed).unwrap_or(trimmed);
    let base = canonical.split(':').next().unwrap_or(canonical).trim();
    if let Some(builtin) = builtins::all()
        .iter()
        .find(|b| canonical_package_slug(b.package).eq_ignore_ascii_case(base))
    {
        return builtin.package.to_owned();
    }
    format!("_/{}", base.to_ascii_lowercase())
}

fn canonical_package_slug(package: &str) -> String {
    let trimmed = package.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let without_scope = without_release
        .strip_prefix("_/")
        .or_else(|| without_release.strip_prefix("local/"))
        .unwrap_or(without_release);
    match without_scope.to_ascii_lowercase().as_str() {
        "flux.3-klein" => "flux-3-klein".to_owned(),
        other => other.to_owned(),
    }
}

fn lineage_id_for_dialect(family_slug: &str, dialect_key: &str) -> String {
    if family_slug == "sdxl" {
        match dialect_key {
            "default" | "base" => "sdxl:base".to_owned(),
            "pony" | "pony-v6" => "sdxl:pony-v6".to_owned(),
            other => format!("sdxl:{other}"),
        }
    } else if dialect_key == "default" {
        family_slug.to_owned()
    } else {
        format!("{family_slug}:{dialect_key}")
    }
}

/// Returns the manifest-derived [`LineageGuideRegistry`] built from Cozy's embedded `cozy.package/1` manifests.
pub fn registry() -> &'static LineageGuideRegistry {
    REGISTRY.get_or_init(|| {
        let mut guides = Vec::new();
        for builtin in builtins::all() {
            let iface = builtin.interface();
            if iface.prompting.is_empty() {
                continue;
            }
            guides.extend(guides_from_interface(builtin.package, builtin.summary, &iface));
        }
        LineageGuideRegistry {
            schema: PACKAGE_GUIDES_SCHEMA.to_owned(),
            version: 1,
            guides,
        }
    })
}

/// Every official Cozy lineage prompt guide, projected from `cozy.package/1` manifests.
pub fn all() -> &'static [LineageGuide] {
    &registry().guides
}

/// Look up an official lineage prompt guide by canonical lineage ID or common alias
/// (for example `"sdxl:pony-v6"`, `"qwen-image-2"`, `"flux.3-klein"`, `"ltx-2-5"`).
pub fn find(lineage: &str) -> Option<&'static LineageGuide> {
    let canonical = canonical_lineage_id(lineage)?;
    all().iter().find(|guide| guide.lineage == canonical)
}

/// What to write a prompt by for `asked`: a lineage, a built-in model or one of its tools. Its rules are the ones the rewriter on
/// this computer follows (`resolve_prompt_guide`). A checkpoint's dialect (`sdxl:pony-v6`) keeps its own.
pub fn for_writing(asked: &str) -> Option<LineageGuide> {
    let plain = node::plain(asked.trim());
    let named = plain.strip_prefix("_/").or_else(|| plain.strip_prefix("local/")).unwrap_or(plain);
    let mut guide = find(named).or_else(|| find(named.split('/').next()?))?.clone();
    if !guide.lineage.contains(':')
        && let Some(builtin) = builtins::find(&package_query_for_lineage(&guide.lineage))
        && let Some(rules) = resolve_prompt_guide(builtin.package, Some(&builtin.interface()))
    {
        guide.prompting.rules = rules;
    }
    Some(guide)
}

/// Resolves the canonical official lineage guide for a tool, optional declared family,
/// and optional default model reference.
pub fn for_tool(
    tool_id: &str,
    family: Option<&str>,
    default_model: Option<&str>,
) -> Option<&'static LineageGuide> {
    let plain = node::plain(tool_id.trim());
    let without_scope = plain
        .strip_prefix("_/")
        .or_else(|| plain.strip_prefix("local/"))
        .unwrap_or(plain);
    let pkg = without_scope
        .split('/')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let lineage = infer_lineage(family.or(pkg), default_model, &[])?;
    find(lineage)
}

/// Resolve the [`PromptDialectProfile`] directly from a parsed `cozy.package/1` [`Interface`]
/// (from a Hub release card or embedded builtin) given an optional function name and checkpoint tags.
pub fn resolve_profile_from_interface(
    iface: &Interface,
    function: Option<&str>,
    tags: &[String],
) -> Option<PromptDialectProfile> {
    let set_name = function
        .and_then(|fn_name| iface.callables.iter().find(|c| c.name == fn_name))
        .and_then(|c| c.prompting.as_deref())
        .or_else(|| {
            iface
                .callables
                .iter()
                .find_map(|c| c.prompting.as_deref())
        })
        .or_else(|| iface.prompting.keys().next().map(String::as_str))?;

    let dialects = iface.prompting.get(set_name)?;
    if let Some(dialect) = dialect_from_tags(tags) {
        let key = normalize_dialect_key(&dialect);
        if let Some(found) = dialects.get(key.as_str()) {
            return Some(found.clone());
        }
    }
    if is_photoreal_checkpoint(None, tags, None)
        && let Some(photoreal) = dialects.get("photoreal")
    {
        return Some(photoreal.clone());
    }
    dialects.get("default").cloned()
}

/// Resolve the [`PromptDialectProfile`] for a tool target (`"flux-2/image"`, `"_/sdxl/generate"`, ...)
/// and explicit checkpoint tags from Cozy's embedded `cozy.package/1` manifests.
pub fn resolve_profile_for_tool(
    tool_id: &str,
    tags: &[String],
) -> Option<PromptDialectProfile> {
    let plain = node::plain(tool_id.trim());
    let without_scope = plain
        .strip_prefix("_/")
        .or_else(|| plain.strip_prefix("local/"))
        .unwrap_or(plain);
    let mut parts = without_scope.split('/').filter(|s| !s.is_empty());
    let first = parts.next().unwrap_or_default();
    let second = parts.next();
    let (pkg, func) = if matches!(first, "_" | "local" | "cozy" | "cozy-creator") {
        (second.unwrap_or_default(), parts.next())
    } else {
        (first, second)
    };

    if let Some(builtin) = builtins::find(pkg) {
        let iface = builtin.interface();
        if let Some(found) = resolve_profile_from_interface(&iface, func, tags) {
            return Some(found);
        }
    }
    // Allow explicit dialect tags (e.g. `dialect:pony`, `dialect:illustrious`, `dialect:noobai`)
    // to resolve even when the tool string is custom or empty.
    if let Some(dialect) = dialect_from_tags(tags) {
        let key = normalize_dialect_key(&dialect);
        if let Some(sdxl) = builtins::find("sdxl") {
            let iface = sdxl.interface();
            if let Some(found) = iface
                .prompting
                .get("image")
                .and_then(|d| d.get(key.as_str()))
            {
                return Some(found.clone());
            }
        }
    }
    None
}

fn normalize_dialect_key(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().replace(['_', ' '], "-").as_str() {
        "pony-v6" | "ponyxl" | "pony-xl" => "pony".to_owned(),
        "illustrious-xl" | "illustriousxl" => "illustrious".to_owned(),
        "noob-ai" | "noobai-xl" | "noob-ai-xl" => "noobai".to_owned(),
        "realistic" | "photorealistic" | "photorealism" => "photoreal".to_owned(),
        "base" => "default".to_owned(),
        other => other.to_owned(),
    }
}

/// Resolves the canonical official lineage ID from explicit `(family, tags)` (`xs-251`).
///
/// Precedence (zero checkpoint-name slug heuristics):
/// 1. Explicit `lineage:<id>` tag.
/// 2. Explicit `dialect:<name>` / `dialect-<name>` tag.
/// 3. Declared `family` (with SDXL refined via explicit `dialect:*` or photoreal tags).
pub fn infer_lineage(
    family: Option<&str>,
    _model_ref: Option<&str>,
    tags: &[String],
) -> Option<&'static str> {
    // 1. Explicit `lineage:*` tag (highest precedence).
    for tag in tags {
        let lower = tag.trim().to_ascii_lowercase();
        if let Some(rest) = lower
            .strip_prefix("lineage:")
            .or_else(|| lower.strip_prefix("lineage-"))
            && let Some(id) = canonical_lineage_id(rest)
        {
            return Some(id);
        }
    }

    // 2. Explicit `dialect:*` / `dialect-*` tag.
    if let Some(dialect) = dialect_from_tags(tags) {
        match normalize_dialect_key(&dialect).as_str() {
            "pony" => return Some("sdxl:pony-v6"),
            "noobai" => return Some("sdxl:noobai"),
            "illustrious" => return Some("sdxl:illustrious"),
            "photoreal" => return Some("sdxl:photoreal"),
            _ => {}
        }
    }

    // 3. Declared family.
    if let Some(raw_family) = family.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(explicit_sdxl) = canonical_sdxl_lineage_id(raw_family) {
            return Some(explicit_sdxl);
        }
        if let Some(non_sdxl) = canonical_non_sdxl_family(raw_family) {
            return Some(non_sdxl);
        }
        if is_sdxl_family(raw_family) {
            return Some(if is_photoreal_checkpoint(None, tags, None) {
                "sdxl:photoreal"
            } else {
                "sdxl:base"
            });
        }
    }

    // 4. Explicit `sdxl` tag without declared family.
    if tags
        .iter()
        .any(|tag| matches!(normalize_tag(tag).as_str(), "sdxl" | "stable-diffusion-xl"))
    {
        return Some(if is_photoreal_checkpoint(None, tags, None) {
            "sdxl:photoreal"
        } else {
            "sdxl:base"
        });
    }

    None
}

fn normalize_tag(tag: &str) -> String {
    tag.trim()
        .to_ascii_lowercase()
        .replace([':', '_', ' '], "-")
}

fn normalize_family_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let without_scope = without_release
        .strip_prefix("_/")
        .or_else(|| without_release.strip_prefix("local/"))
        .unwrap_or(without_release)
        .trim();
    without_scope.to_ascii_lowercase().replace(['_', ' '], "-")
}

fn canonical_sdxl_lineage_id(raw: &str) -> Option<&'static str> {
    let norm = raw.trim().to_ascii_lowercase().replace(['_', ' '], "-");
    match norm.as_str() {
        "sdxl:base" | "sdxl:default" => Some("sdxl:base"),
        "sdxl:photoreal" | "sdxl:realistic" => Some("sdxl:photoreal"),
        "sdxl:illustrious" | "illustrious" => Some("sdxl:illustrious"),
        "sdxl:pony-v6" | "sdxl:pony" | "pony" | "pony-v6" => Some("sdxl:pony-v6"),
        "sdxl:noobai" | "noobai" => Some("sdxl:noobai"),
        _ => None,
    }
}

fn canonical_non_sdxl_family(raw: &str) -> Option<&'static str> {
    match normalize_family_key(raw).as_str() {
        "qwen-image-2" | "qwen-image2" | "qwen-image" => Some("qwen-image-2"),
        "ideogram-4-6" | "ideogram-4.6" | "ideogram46" | "ideogram-4" => Some("ideogram-4-6"),
        "fibo-2" | "fibo2" => Some("fibo-2"),
        "flux-2" | "flux2" | "flux-2-klein" | "flux.2-klein" => Some("flux-2"),
        "flux-3-klein" | "flux.3-klein" | "flux3-klein" => Some("flux-3-klein"),
        "minimax-h3-image" => Some("minimax-h3-image"),
        "p-h3-image" | "ph3-image" => Some("p-h3-image"),
        "krea-2" | "krea2" => Some("krea-2"),
        "hidream-o1" => Some("hidream-o1"),
        "hunyuan-image-3" | "hunyuan-image3" => Some("hunyuan-image-3"),
        "anima" => Some("anima"),
        "moss-image" | "moss" => Some("moss-image"),
        "minimax-h3" | "minimaxh3" | "h3" => Some("minimax-h3"),
        "ltx-2.5" | "ltx-2-5" | "ltx25" => Some("ltx-2.5"),
        "kandinsky-6" | "kandinsky6" | "kandinsky-6.0" => Some("kandinsky-6"),
        "hy-nomas" | "hynomas" | "steppe-h3-video" => Some("hy-nomas"),
        _ => None,
    }
}

fn canonical_lineage_id(raw: &str) -> Option<&'static str> {
    if let Some(sdxl) = canonical_sdxl_lineage_id(raw) {
        return Some(sdxl);
    }
    if is_sdxl_family(raw) {
        return Some("sdxl:base");
    }
    canonical_non_sdxl_family(raw)
}

fn is_sdxl_family(raw: &str) -> bool {
    matches!(
        normalize_family_key(raw).as_str(),
        "sdxl" | "stable-diffusion-xl"
    )
}

fn is_photoreal_tag(tag: &str) -> bool {
    matches!(
        normalize_tag(tag).as_str(),
        "photoreal" | "photorealistic" | "photorealism" | "realistic" | "realism" | "dialect-photoreal"
    )
}

/// Detects photorealistic checkpoints strictly from explicit Hub tags and [`ModelExpert`] style
/// metadata (no checkpoint-name slug heuristics, `xs-251`).
pub fn is_photoreal_checkpoint(
    _model_ref: Option<&str>,
    tags: &[String],
    expert: Option<&ModelExpert>,
) -> bool {
    tags.iter().any(|tag| is_photoreal_tag(tag))
        || expert.is_some_and(|exp| exp.styles.iter().any(|style| is_photoreal_tag(style)))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    const EXPECTED_LINEAGES: &[&str] = &[
        "qwen-image-2",
        "ideogram-4-6",
        "fibo-2",
        "flux-2",
        "flux-3-klein",
        "minimax-h3-image",
        "p-h3-image",
        "krea-2",
        "hidream-o1",
        "hunyuan-image-3",
        "anima",
        "moss-image",
        "sdxl:base",
        "sdxl:photoreal",
        "sdxl:illustrious",
        "sdxl:pony-v6",
        "sdxl:noobai",
        "minimax-h3",
        "ltx-2.5",
        "kandinsky-6",
        "hy-nomas",
    ];

    /// Someone writing the whole prompt has what the rewriter is given, word for word, for a model or one of its tools.
    #[test]
    fn a_guide_to_write_by_is_the_rewriters_own() {
        let h3 = include_str!("../../models/minimax-h3/PROMPT_GUIDE.md");
        let image = include_str!("../../models/minimax-h3/PROMPT_GUIDE_IMAGE.md");
        let p_h3 = include_str!("../../models/minimax-h3/PROMPT_GUIDE_PH3.md");
        for (asked, own) in [
            ("minimax-h3", h3),
            ("minimax-h3/generate", h3),
            ("_/minimax-h3/edit@0.17.0", h3),
            ("minimax-h3-image", image),
            ("p-h3-image/image", p_h3),
            ("flux.3-klein/image", include_str!("../../models/flux-3-klein/PROMPT_GUIDE.md")),
            ("qwen-image-2", include_str!("../../models/qwen-image-2/PROMPT_GUIDE.md")),
        ] {
            assert_eq!(for_writing(asked).unwrap().prompting.rules, own.trim(), "{asked}");
        }
        for builtin in builtins::all() {
            let Some(guide) = for_writing(builtin.package).filter(|guide| !guide.lineage.contains(':')) else { continue };
            assert_eq!(Some(guide.prompting.rules), resolve_prompt_guide(builtin.package, Some(&builtin.interface())), "{}", builtin.package);
        }
        // Auto routing and a workflow's `guide` still read the short rules, and a checkpoint's dialect keeps its own.
        assert_ne!(find("minimax-h3").unwrap().prompting.rules, h3.trim());
        assert_eq!(for_writing("sdxl:pony-v6").as_ref(), find("sdxl:pony-v6"));
        assert_eq!(for_writing("acme/widget"), None);
    }

    #[test]
    fn manifest_derived_registry_contains_all_unique_lineages() {
        let reg = registry();
        assert_eq!(reg.schema, PACKAGE_GUIDES_SCHEMA);
        assert_eq!(reg.version, 1);
        assert_eq!(reg.guides.len(), EXPECTED_LINEAGES.len());

        let mut seen = HashSet::new();
        for guide in &reg.guides {
            assert!(
                seen.insert(guide.lineage.as_str()),
                "duplicate lineage ID: {}",
                guide.lineage
            );
            assert!(!guide.family.is_empty(), "{} missing family", guide.lineage);
            assert!(!guide.summary.is_empty(), "{} missing summary", guide.lineage);
            assert!(!guide.prompting.rules.is_empty(), "{} missing rules", guide.lineage);
        }

        for expected in EXPECTED_LINEAGES {
            let found = find(expected).unwrap_or_else(|| panic!("missing lineage {expected}"));
            assert_eq!(found.lineage, *expected);
        }
    }

    #[test]
    fn json_schema_hints_exist_for_ideogram_and_fibo() {
        let ideogram = find("ideogram-4-6").expect("ideogram-4-6");
        assert_eq!(ideogram.prompting.dialect, "json");
        assert!(ideogram.prompting.json_schema_hint.is_some());

        let fibo = find("fibo-2").expect("fibo-2");
        assert_eq!(fibo.prompting.dialect, "json");
        assert!(fibo.prompting.json_schema_hint.is_some());
    }

    #[test]
    fn infer_lineage_uses_explicit_dialect_tags_without_slug_heuristics() {
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("org/any-name"), &["dialect:pony".into()]),
            Some("sdxl:pony-v6")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("org/any-name"), &["dialect-illustrious".into()]),
            Some("sdxl:illustrious")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("org/any-name"), &["dialect:noobai".into()]),
            Some("sdxl:noobai")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("org/any-name"), &["photoreal".into()]),
            Some("sdxl:photoreal")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("org/my-pony-v6-mix"), &[]),
            Some("sdxl:base"),
            "untagged checkpoints must not use fragile slug heuristics"
        );
        assert_eq!(infer_lineage(Some("flux2"), None, &[]), Some("flux-2"));
        assert_eq!(
            infer_lineage(Some("flux.3-klein"), None, &[]),
            Some("flux-3-klein")
        );
        assert_eq!(infer_lineage(Some("ltx25"), None, &[]), Some("ltx-2.5"));
    }

    #[test]
    fn resolve_profile_preserves_top_p_top_k_and_thinking_from_manifest() {
        let profile = resolve_profile_for_tool("_/flux-2/generate", &[]).expect("flux-2 profile");
        assert_eq!(profile.id, "flux-2");
        assert_eq!(profile.rewriter.top_p, Some(0.9));
        assert_eq!(profile.rewriter.top_k, Some(40));
        // Owner decision (2026-12-18): Qwen-4 prompt enhancement defaults to `thinking=false`.
        assert_eq!(profile.rewriter.thinking, Some(false));
        assert!(profile.edit_rules.is_some());

        let pony = resolve_profile_for_tool("sdxl/image", &["dialect:pony".into()]).expect("pony");
        assert_eq!(pony.id, "dialect-pony");
        assert_eq!(pony.rewriter.thinking, Some(false));
        assert!(pony.rules.contains("score_9"));
    }

    #[test]
    fn from_hub_json_parses_package_guides_v1_and_rejects_legacy_lineage_guides() {
        // Exact tensorhub#1726 GET /v1/guides response shape (`cozy.package.guides/1`).
        let flux_builtin = builtins::find("_/flux-2").expect("flux-2 builtin");
        let flux_manifest = flux_builtin.interface_value();
        let v50_payload = serde_json::json!({
            "schema": PACKAGE_GUIDES_SCHEMA,
            "guides": [
                {
                    "package": "_/flux-2",
                    "release": flux_builtin.release,
                    "family": "flux-2",
                    "summary": flux_builtin.summary,
                    "prompting": flux_manifest["prompting"],
                    "updated_at": "2026-12-16T00:00:00Z"
                }
            ]
        });
        let parsed = LineageGuideRegistry::from_hub_json(v50_payload)
            .expect("cozy.package.guides/1 must parse");
        assert_eq!(parsed.schema, PACKAGE_GUIDES_SCHEMA);
        assert_eq!(parsed.version, 1);
        assert_eq!(parsed.guides.len(), 1);
        assert_eq!(parsed.guides[0].lineage, "flux-2");
        assert_eq!(parsed.guides[0].family, "flux-2");
        assert!(!parsed.guides[0].prompting.rules.is_empty());

        // Legacy `cozy.lineage.guides/1` was hard-cut in `cr-405` Wave 3 (Owner decision 2026-12-18).
        let retired_payload = serde_json::json!({
            "schema": "cozy.lineage.guides/1",
            "guides": []
        });
        let err = LineageGuideRegistry::from_hub_json(retired_payload)
            .expect_err("retired cozy.lineage.guides/1 must be rejected");
        assert!(err.contains("unsupported /v1/guides schema"));

        // Query mapping from lineage IDs to package slugs.
        assert_eq!(package_query_for_lineage("sdxl:pony-v6"), "_/sdxl");
        assert_eq!(package_query_for_lineage("flux-3-klein"), "_/flux.3-klein");
        assert_eq!(package_query_for_lineage("acme/custom"), "acme/custom");
    }
}
