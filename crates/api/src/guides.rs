//! Official Cozy Lineage Prompt Guides (`cozy.lineage.guides/1`).
//!
//! Prompting expertise belongs to the model family / checkpoint lineage — not per-org or per-repo
//! copy-paste. The canonical registry lives in `crates/api/guides/lineages.json` and is compiled
//! into Cozy so `calcifer`, `cli`, and `engine` work 100% offline. Community checkpoints inherit
//! their official guide by declaring or resolving their `family` + `lineage` (for example,
//! `person-a/my-pony-v6-mix` resolves to `sdxl:pony-v6`).

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::{
    calcifer::{
        hub::{ModelExpert, ModelExpertPrompting, ModelExpertRecommended},
        node,
    },
    model_ref,
};

/// Schema identifier declared by `crates/api/guides/lineages.json`.
pub const SCHEMA: &str = "cozy.lineage.guides/1";

/// Embedded canonical `cozy.lineage.guides/1` JSON document.
/// TensorHub mirrors this exact file byte-for-byte for read-only `GET /v1/guides`.
pub const LINEAGES_JSON: &str = include_str!("../guides/lineages.json");

static REGISTRY: OnceLock<LineageGuideRegistry> = OnceLock::new();

/// Versioned top-level document stored in `crates/api/guides/lineages.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineageGuideRegistry {
    pub schema: String,
    pub version: u32,
    pub guides: Vec<LineageGuide>,
}

/// Official Cozy prompting guide for one model family / checkpoint lineage.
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
    /// Authoritative prompting instructions distilled from the model's official guide.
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

/// Returns the parsed embedded [`LineageGuideRegistry`].
pub fn registry() -> &'static LineageGuideRegistry {
    REGISTRY.get_or_init(|| {
        serde_json::from_str(LINEAGES_JSON)
            .expect("embedded crates/api/guides/lineages.json is valid JSON")
    })
}

/// Every official Cozy lineage prompt guide, in canonical registry order.
pub fn all() -> &'static [LineageGuide] {
    &registry().guides
}

/// Look up an official lineage prompt guide by canonical lineage ID or common alias
/// (for example `"sdxl:pony-v6"`, `"qwen-image-2"`, `"flux.3-klein"`, `"ltx-2-5"`).
pub fn find(lineage: &str) -> Option<&'static LineageGuide> {
    let canonical = canonical_lineage_id(lineage)?;
    all().iter().find(|guide| guide.lineage == canonical)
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

/// Infers the canonical official lineage ID from optional `(family, model_ref, tags)`.
///
/// Precedence:
/// 1. Explicit `lineage:<id>` / `dialect-<name>` / `dialect:<name>` tags.
/// 2. Declared `family` (with SDXL refined into `sdxl:pony-v6`, `sdxl:noobai`,
///    `sdxl:illustrious`, `sdxl:photoreal`, or `sdxl:base`).
/// 3. General dialect tags and checkpoint slug heuristics (so community checkpoints such as
///    `person-a/my-pony-v6-mix` automatically inherit `sdxl:pony-v6`).
pub fn infer_lineage(
    family: Option<&str>,
    model_ref: Option<&str>,
    tags: &[String],
) -> Option<&'static str> {
    // 1. Explicit `lineage:*` tag (highest precedence).
    for tag in tags {
        let trimmed = tag.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower
            .strip_prefix("lineage:")
            .or_else(|| lower.strip_prefix("lineage-"))
            && let Some(id) = canonical_lineage_id(rest)
        {
            return Some(id);
        }
    }

    // 2. Explicit `dialect-*` / `dialect:*` tags (override conflicting slugs and general tags).
    if has_explicit_dialect_tag(tags, "pony") {
        return Some("sdxl:pony-v6");
    }
    if has_explicit_dialect_tag(tags, "noobai") {
        return Some("sdxl:noobai");
    }
    if has_explicit_dialect_tag(tags, "illustrious") {
        return Some("sdxl:illustrious");
    }

    // 3. Declared family (exact lineage ID, non-SDXL family, or SDXL sub-lineage).
    if let Some(raw_family) = family.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(explicit_sdxl) = canonical_sdxl_lineage_id(raw_family) {
            return Some(explicit_sdxl);
        }
        if let Some(non_sdxl) = canonical_non_sdxl_family(raw_family) {
            return Some(non_sdxl);
        }
        if is_sdxl_family(raw_family) {
            return Some(infer_sdxl_sublineage(model_ref, tags));
        }
    }

    // 4. General SDXL dialect tags / checkpoint slug heuristics when family is omitted or generic.
    if let Some(dialect_lineage) = infer_sdxl_dialect_only(model_ref, tags) {
        return Some(dialect_lineage);
    }

    // 5. Non-SDXL model slug fallback when family is absent.
    if let Some(model) = model_ref
        && let Some(non_sdxl) = infer_non_sdxl_from_slug(model)
    {
        return Some(non_sdxl);
    }

    // 6. General SDXL tag or slug fallback.
    if is_sdxl_hint(model_ref, tags) {
        return Some(if is_photoreal_checkpoint(model_ref, tags, None) {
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
        "sdxl:base" => Some("sdxl:base"),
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

fn has_explicit_dialect_tag(tags: &[String], needle: &str) -> bool {
    let exact = format!("dialect-{needle}");
    tags.iter().any(|tag| normalize_tag(tag) == exact)
}

fn has_general_dialect_tag(tags: &[String], needle: &str) -> bool {
    let suffix = format!("-{needle}");
    tags.iter().any(|tag| {
        let norm = normalize_tag(tag);
        norm == needle
            || norm.ends_with(&suffix)
            || (needle == "pony" && matches!(norm.as_str(), "pony-xl" | "ponyxl"))
            || (needle == "illustrious"
                && matches!(norm.as_str(), "illustriousxl" | "illustrious-xl"))
            || (needle == "noobai"
                && matches!(norm.as_str(), "noob-ai" | "noobai-xl" | "noob-ai-xl"))
    })
}

/// Matches `pony` or `ponyxl` on separator or CamelCase boundaries so slugs such as
/// `purplesmartai/pony-diffusion-v6-xl`, `person-a/my-pony-v6-mix`, and `ponyDiffusionV6XL`
/// match while innocent words like `ponytail` do not.
fn contains_pony_token(raw: &str) -> bool {
    for segment in raw.split(|c: char| !c.is_ascii_alphanumeric()) {
        if segment.is_empty() {
            continue;
        }
        let lower = segment.to_ascii_lowercase();
        if lower == "pony" || lower == "ponyxl" {
            return true;
        }
        let bytes = segment.as_bytes();
        let mut idx = 0;
        while let Some(rel) = lower[idx..].find("pony") {
            let start = idx + rel;
            let end = start + 4;
            let boundary_before = start == 0
                || (bytes[start].is_ascii_uppercase() && bytes[start - 1].is_ascii_lowercase());
            let boundary_after = end == bytes.len()
                || bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit();
            if boundary_before && boundary_after {
                return true;
            }
            idx = start + 1;
        }
    }
    false
}

fn contains_word_token(raw: &str, needle: &str) -> bool {
    raw.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|seg| seg.eq_ignore_ascii_case(needle))
}

fn clean_model_base(model: &str) -> &str {
    let trimmed = model.trim();
    let without_pin = trimmed.split('@').next().unwrap_or(trimmed);
    let (base, _) = model_ref::components(without_pin);
    base
}

fn infer_sdxl_dialect_only(model_ref: Option<&str>, tags: &[String]) -> Option<&'static str> {
    if has_general_dialect_tag(tags, "pony") {
        return Some("sdxl:pony-v6");
    }
    if has_general_dialect_tag(tags, "noobai") {
        return Some("sdxl:noobai");
    }
    if has_general_dialect_tag(tags, "illustrious") {
        return Some("sdxl:illustrious");
    }

    let base = clean_model_base(model_ref?);
    let lower = base.to_ascii_lowercase().replace(['_', ' '], "-");
    if contains_pony_token(base) {
        Some("sdxl:pony-v6")
    } else if lower.contains("noobai") || lower.contains("noob-ai") {
        Some("sdxl:noobai")
    } else if lower.contains("illustrious")
        || lower.contains("hassaku")
        || lower.contains("nova-anime")
    {
        Some("sdxl:illustrious")
    } else {
        None
    }
}

fn is_photoreal_tag(tag: &str) -> bool {
    matches!(
        normalize_tag(tag).as_str(),
        "photoreal" | "photorealistic" | "photorealism" | "realistic" | "realism"
    )
}

/// Detects photorealistic fine-tunes across SDXL, Pony, and Illustrious checkpoint lineages
/// (e.g. `cyberdelia/cyberrealistic-pony`, `stable-yogi/realism-illustrious`, `juggernaut-xl`).
pub fn is_photoreal_checkpoint(
    model_ref: Option<&str>,
    tags: &[String],
    expert: Option<&ModelExpert>,
) -> bool {
    if let Some(m) = model_ref {
        let lower = clean_model_base(m)
            .to_ascii_lowercase()
            .replace(['_', ' '], "-");
        if lower.contains("photoreal")
            || lower.contains("realistic")
            || lower.contains("realism")
            || lower.contains("realvis")
            || lower.contains("juggernaut")
            || lower.contains("epicrealism")
            || lower.contains("cyberrealistic")
        {
            return true;
        }
    }
    tags.iter().any(|tag| is_photoreal_tag(tag))
        || expert.is_some_and(|exp| exp.styles.iter().any(|style| is_photoreal_tag(style)))
}

fn infer_sdxl_sublineage(model_ref: Option<&str>, tags: &[String]) -> &'static str {
    if let Some(dialect) = infer_sdxl_dialect_only(model_ref, tags) {
        return dialect;
    }
    if is_photoreal_checkpoint(model_ref, tags, None) {
        "sdxl:photoreal"
    } else {
        "sdxl:base"
    }
}

fn is_sdxl_hint(model_ref: Option<&str>, tags: &[String]) -> bool {
    if tags
        .iter()
        .any(|tag| matches!(normalize_tag(tag).as_str(), "sdxl" | "stable-diffusion-xl"))
    {
        return true;
    }
    model_ref.is_some_and(|m| {
        let lower = clean_model_base(m)
            .to_ascii_lowercase()
            .replace(['_', ' '], "-");
        lower.contains("sdxl") || lower.contains("stable-diffusion-xl")
    })
}

fn infer_non_sdxl_from_slug(model: &str) -> Option<&'static str> {
    let base = clean_model_base(model);
    let lower = base.to_ascii_lowercase().replace(['_', ' '], "-");

    if lower.contains("minimax-h3-image") {
        Some("minimax-h3-image")
    } else if lower.contains("p-h3-image") || lower.contains("ph3-image") {
        Some("p-h3-image")
    } else if lower.contains("qwen-image-2") || lower.contains("qwen-image2") {
        Some("qwen-image-2")
    } else if lower.contains("ideogram-4-6")
        || lower.contains("ideogram-4.6")
        || lower.contains("ideogram46")
    {
        Some("ideogram-4-6")
    } else if lower.contains("fibo-2") || lower.contains("fibo2") {
        Some("fibo-2")
    } else if lower.contains("flux-3-klein")
        || lower.contains("flux.3-klein")
        || lower.contains("flux3-klein")
    {
        Some("flux-3-klein")
    } else if lower.contains("flux-2") || lower.contains("flux2") {
        Some("flux-2")
    } else if lower.contains("krea-2") || lower.contains("krea2") {
        Some("krea-2")
    } else if lower.contains("hidream-o1") {
        Some("hidream-o1")
    } else if lower.contains("hunyuan-image-3") || lower.contains("hunyuan-image3") {
        Some("hunyuan-image-3")
    } else if lower.contains("moss-image") {
        Some("moss-image")
    } else if lower.contains("minimax-h3") || lower.contains("minimaxh3") {
        Some("minimax-h3")
    } else if lower.contains("ltx-2.5") || lower.contains("ltx-2-5") || lower.contains("ltx25") {
        Some("ltx-2.5")
    } else if contains_word_token(base, "anima") {
        Some("anima")
    } else {
        None
    }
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
    ];

    #[test]
    fn embedded_registry_parses_cleanly_with_all_19_unique_lineages() {
        let reg = registry();
        assert_eq!(reg.schema, SCHEMA);
        assert_eq!(reg.version, 1);
        assert_eq!(reg.guides.len(), EXPECTED_LINEAGES.len());

        let mut seen = HashSet::new();
        for guide in &reg.guides {
            assert!(
                seen.insert(guide.lineage.as_str()),
                "duplicate lineage ID: {}",
                guide.lineage
            );
            assert!(
                !guide.lineage.is_empty()
                    && guide.lineage.chars().all(|c| {
                        c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | ':' | '.')
                    }),
                "invalid lineage slug: {}",
                guide.lineage
            );
            assert!(!guide.family.is_empty(), "{} missing family", guide.lineage);
            assert!(
                !guide.summary.is_empty(),
                "{} missing summary",
                guide.lineage
            );
            assert!(
                !guide.capabilities.is_empty(),
                "{} missing capabilities",
                guide.lineage
            );
            if guide.family == "sdxl" {
                assert!(
                    !guide.capabilities.iter().any(|c| c == "edit"),
                    "{} must not advertise instruction-based edit capability",
                    guide.lineage
                );
            }
            assert!(!guide.styles.is_empty(), "{} missing styles", guide.lineage);
            assert!(
                !guide.prompting.dialect.is_empty(),
                "{} missing dialect",
                guide.lineage
            );
            assert!(
                !guide.prompting.rules.is_empty(),
                "{} missing prompting rules",
                guide.lineage
            );
            if guide.prompting.supports_negative_prompt {
                assert!(
                    guide
                        .prompting
                        .default_negative_prompt
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty()),
                    "{} supports negative prompt but lacks default_negative_prompt",
                    guide.lineage
                );
            } else {
                assert!(
                    guide.prompting.default_negative_prompt.is_none(),
                    "{} does not support negative prompt but set default_negative_prompt",
                    guide.lineage
                );
            }
            if let Some(hint) = guide.prompting.json_schema_hint.as_deref() {
                let parsed: serde_json::Value = serde_json::from_str(hint)
                    .unwrap_or_else(|e| panic!("{} invalid json_schema_hint: {e}", guide.lineage));
                assert!(
                    parsed.is_object(),
                    "{} json_schema_hint must be object",
                    guide.lineage
                );
            }
            assert!(
                !guide.recommended.aspect_ratios.is_empty(),
                "{} missing recommended aspect_ratios",
                guide.lineage
            );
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
    fn infer_lineage_maps_community_checkpoints_and_avoids_false_positives() {
        // Community checkpoints inherit their official lineage automatically.
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("person-a/my-pony-v6-mix"), &[]),
            Some("sdxl:pony-v6")
        );
        assert_eq!(
            infer_lineage(None, Some("person-a/my-pony-v6-mix@0.1.0"), &[]),
            Some("sdxl:pony-v6")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("person-b/my-illustrious-anime"), &[]),
            Some("sdxl:illustrious")
        );
        assert_eq!(
            infer_lineage(None, Some("person-b/my-illustrious-anime"), &[]),
            Some("sdxl:illustrious")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("l-a-x/noobai-xl@1.0.0"), &[]),
            Some("sdxl:noobai")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("kandooai/juggernaut-xl@0.1.0"), &[]),
            Some("sdxl:photoreal")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("cyberdelia/cyberrealistic-pony"), &[]),
            Some("sdxl:pony-v6")
        );
        assert_eq!(
            infer_lineage(Some("sdxl"), Some("stabilityai/sdxl@1.0.0"), &[]),
            Some("sdxl:base")
        );

        // Explicit `lineage:*` and `dialect-*` tags take precedence over conflicting slugs.
        assert_eq!(
            infer_lineage(
                Some("sdxl"),
                Some("studio/pony-merge-v2"),
                &["dialect-illustrious".into()]
            ),
            Some("sdxl:illustrious")
        );
        assert_eq!(
            infer_lineage(
                Some("sdxl"),
                Some("studio/custom-mix"),
                &["lineage:sdxl:noobai".into()]
            ),
            Some("sdxl:noobai")
        );

        // NoobAI takes precedence over Illustrious when both appear.
        assert_eq!(
            infer_lineage(
                Some("sdxl"),
                Some("org/noobai-illustrious-xl"),
                &["illustrious".into(), "noobai".into()]
            ),
            Some("sdxl:noobai")
        );

        // Innocent words containing `pony` or `anima` do not false-match.
        assert_eq!(
            infer_lineage(
                Some("sdxl"),
                Some("studio/ponytail-portrait-xl"),
                &["ponytail".into(), "sdxl".into()]
            ),
            Some("sdxl:base")
        );
        assert_eq!(
            infer_lineage(None, Some("studio/wild-animal-sdxl"), &[]),
            Some("sdxl:base")
        );
        assert_eq!(
            infer_lineage(None, Some("circlestone-labs/anima@1.0.0"), &[]),
            Some("anima")
        );

        // Non-SDXL family aliases resolve cleanly.
        assert_eq!(infer_lineage(Some("flux2"), None, &[]), Some("flux-2"));
        assert_eq!(
            infer_lineage(Some("flux.3-klein"), None, &[]),
            Some("flux-3-klein")
        );
        assert_eq!(infer_lineage(Some("ltx25"), None, &[]), Some("ltx-2.5"));
        assert_eq!(
            infer_lineage(None, Some("minimax/minimax-h3-image@0.3.0"), &[]),
            Some("minimax-h3-image")
        );
        assert_eq!(
            infer_lineage(None, Some("minimax/minimax-h3@0.17.0"), &[]),
            Some("minimax-h3")
        );
    }

    #[test]
    fn for_tool_and_to_model_expert_cover_builtin_tools() {
        let qwen = for_tool("qwen-image-2/image", None, None).expect("qwen guide");
        assert_eq!(qwen.lineage, "qwen-image-2");
        let expert = qwen.to_model_expert();
        assert_eq!(expert.summary.as_deref(), Some(qwen.summary.as_str()));
        assert_eq!(
            expert.prompting.as_ref().and_then(|p| p.dialect.as_deref()),
            Some("natural")
        );

        assert_eq!(
            for_tool("flux.3-klein/image", None, None).map(|g| g.lineage.as_str()),
            Some("flux-3-klein")
        );
        assert_eq!(
            for_tool("sdxl/image", Some("sdxl"), Some("stabilityai/sdxl@1.0.0"))
                .map(|g| g.lineage.as_str()),
            Some("sdxl:base")
        );
        assert!(for_tool("birefnet/remove_background", None, None).is_none());
        assert!(for_tool("cozy/edit", None, None).is_none());
    }
}
