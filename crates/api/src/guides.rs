//! Official Cozy Prompting Guides derived directly from `cozy.package/1` package manifests (`xs-251`).
//!
//! There is ONE source of prompting rules: each package's `cozy.package/1` manifest (`prompt_guide`
//! / `PROMPT_GUIDE.md` + optional discovery tags under `prompting`). `GET /v1/guides` on the Hub is
//! a projection of each package's newest release, and offline `registry()` / `find()` project the
//! exact same shape from Cozy's embedded first-party `cozy.package/1` manifests (or any `.wasm`
//! release card's `Interface`).

use std::{collections::BTreeMap, sync::OnceLock};

use cozy_plugin_spec::PromptForm;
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
    package_manifest::PromptProfile,
};

/// Canonical `cozy.package/1` schema identifier served by TensorHub `GET /v1/guides` and offline projections.
pub const PACKAGE_GUIDES_SCHEMA: &str = "cozy.package.guides/1";

/// Canonical MiniMax-H3 Director & Timeline Guide (`crates/models/minimax-h3/DIRECTOR_GUIDE.md`, `cl-1846`).
pub const MINIMAX_H3_DIRECTOR_GUIDE: &str = cozy_model_catalog::models::minimax_h3::DIRECTOR_GUIDE;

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
    pub prompt_guide: Option<String>,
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

/// Official Cozy prompting guide projected from one package manifest (`xs-251`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineageGuide {
    /// Canonical lineage identifier (`qwen-image-2`, `flux-3-klein`, `minimax-h3`, etc.).
    pub lineage: String,
    /// Underlying model family slug (`flux-3-klein`, `minimax-h3`, etc.).
    pub family: String,
    /// Concise human-readable summary of what this lineage excels at.
    pub summary: String,
    /// Supported capabilities (`t2i`, `edit`, `ref`, `typography`, `t2v`, `i2v`, `ref2v`, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    /// Representative style affinities (`realistic`, `anime`, `illustration`, `cinematic`, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub styles: Vec<String>,
    /// Authoritative prompting rules (`PROMPT_GUIDE.md`), dialect, and negative prompt support.
    pub prompting: LineagePrompting,
    /// Suggested inference defaults for this lineage.
    pub recommended: LineageRecommended,
}

/// Prompting conventions and rules for a [`LineageGuide`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineagePrompting {
    /// Canonical prompt dialect (`natural`, `six_section`, ...).
    pub dialect: String,
    /// Authoritative prompting instructions (`PROMPT_GUIDE.md` or manifest `rules`).
    pub rules: String,
    /// Whether this lineage accepts a separate `negative_prompt` field.
    pub supports_negative_prompt: bool,
    /// Optional recommended baseline negative prompt (kept for Hub wire compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_negative_prompt: Option<String>,
    /// Optional anti-patterns list (kept for Hub wire compatibility).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid: Vec<String>,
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

/// Project prompting metadata from a single parsed `cozy.package/1` [`Interface`] into [`LineageGuide`] rows.
/// Keeps concise `profile.rules` for catalog/discovery listings (`find()` / `cozy explain --catalog`),
/// while [`for_writing`] resolves the full `PROMPT_GUIDE.md` via [`resolve_prompt_guide`]. Falls back
/// to `iface.prompt_guide` only when a third-party package provides `prompt_guide` without a `prompting` map.
pub fn guides_from_interface(package: &str, summary: &str, iface: &Interface) -> Vec<LineageGuide> {
    let mut guides = guides_from_prompting(package, summary, &iface.prompting);
    if guides.is_empty()
        && let Some(guide_text) = iface.prompt_guide.as_deref().map(str::trim).filter(|s| !s.is_empty())
    {
        let slug = canonical_package_slug(package);
        guides.push(LineageGuide {
            lineage: slug.clone(),
            family: slug,
            summary: summary.to_owned(),
            capabilities: Vec::new(),
            styles: Vec::new(),
            prompting: LineagePrompting {
                dialect: "natural".to_owned(),
                rules: guide_text.to_owned(),
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: Vec::new(),
            },
            recommended: LineageRecommended::default(),
        });
    }
    guides
}

/// Project a `cozy.package/1` `prompting` map (`set_name -> dialect_key -> profile`) into [`LineageGuide`] rows.
pub fn guides_from_prompting(
    package: &str,
    summary: &str,
    prompting: &BTreeMap<String, BTreeMap<String, PromptProfile>>,
) -> Vec<LineageGuide> {
    guides_from_prompting_with_guide(package, summary, prompting, None)
}

fn guides_from_prompting_with_guide(
    package: &str,
    summary: &str,
    prompting: &BTreeMap<String, BTreeMap<String, PromptProfile>>,
    guide_override: Option<&str>,
) -> Vec<LineageGuide> {
    let family_slug = canonical_package_slug(package);
    let mut guides = Vec::new();
    for dialects in prompting.values() {
        for (dialect_key, profile) in dialects {
            guides.push(guide_from_profile(
                &family_slug,
                summary,
                dialect_key,
                profile,
                guide_override,
            ));
        }
    }
    guides
}

fn guide_from_profile(
    family_slug: &str,
    summary: &str,
    dialect_key: &str,
    profile: &PromptProfile,
    guide_override: Option<&str>,
) -> LineageGuide {
    let lineage = if dialect_key == "default" {
        family_slug.to_owned()
    } else {
        format!("{family_slug}:{dialect_key}")
    };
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
    let rules = guide_override
        .map(str::to_owned)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| profile.rules.clone());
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
            rules,
            supports_negative_prompt: profile.supports_negative_prompt,
            default_negative_prompt: None,
            avoid: Vec::new(),
        },
        recommended,
    }
}

fn guides_from_prompting_value(
    package: &str,
    summary: &str,
    raw: &Value,
    guide_override: Option<&str>,
) -> Vec<LineageGuide> {
    if let Ok(nested) =
        serde_json::from_value::<BTreeMap<String, BTreeMap<String, PromptProfile>>>(raw.clone())
        && !nested.is_empty()
    {
        return guides_from_prompting_with_guide(package, summary, &nested, guide_override);
    }
    if let Ok(flat) = serde_json::from_value::<BTreeMap<String, PromptProfile>>(raw.clone())
        && !flat.is_empty()
    {
        let family_slug = canonical_package_slug(package);
        return flat
            .iter()
            .map(|(dialect_key, profile)| {
                guide_from_profile(&family_slug, summary, dialect_key, profile, guide_override)
            })
            .collect();
    }
    if let Some(guide_text) = guide_override.map(str::trim).filter(|s| !s.is_empty()) {
        let slug = canonical_package_slug(package);
        return vec![LineageGuide {
            lineage: slug.clone(),
            family: slug,
            summary: summary.to_owned(),
            capabilities: Vec::new(),
            styles: Vec::new(),
            prompting: LineagePrompting {
                dialect: "natural".to_owned(),
                rules: guide_text.to_owned(),
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: Vec::new(),
            },
            recommended: LineageRecommended::default(),
        }];
    }
    Vec::new()
}

impl LineageGuideRegistry {
    /// Parse a Hub `GET /v1/guides` JSON payload (`schema: "cozy.package.guides/1"`), projecting
    /// every package's prompting guides into [`LineageGuide`] rows.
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
                    row.prompt_guide.as_deref(),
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
/// lineage or package query (e.g. `"flux-3-klein"` -> `"_/flux.3-klein"`).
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

/// Returns the manifest-derived [`LineageGuideRegistry`] built from Cozy's embedded `cozy.package/1` manifests.
pub fn registry() -> &'static LineageGuideRegistry {
    REGISTRY.get_or_init(|| {
        let mut guides = Vec::new();
        for builtin in builtins::all() {
            let iface = builtin.interface();
            if iface.prompting.is_empty() && iface.prompt_guide.is_none() {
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
/// (for example `"qwen-image-2"`, `"flux.3-klein"`, `"minimax-h3"`).
pub fn find(lineage: &str) -> Option<&'static LineageGuide> {
    let canonical = canonical_lineage_id(lineage)?;
    all().iter().find(|guide| guide.lineage == canonical)
}

const IN_PLAIN_TEXT: &str = "**The finished prompt is plain text and no JSON:** each section's name as a heading with a colon, then its text (`overall_soundscape: Wind in the trees.`), a blank line between sections. In `subject_definitions` and `retention_analysis` each person or thing has a line of its own. `references` and `params` aren't part of it.\n\n";

/// H3's guide without what only its rewriter is asked: the request it gets, the object it answers with, which pictures it picks and what it sets.
fn without_envelope(guide: &str) -> String {
    let sections = guide.split("\n## ").skip(1).filter(|section| !["Parameter Inference Rules", "Example Output"].iter().any(|own| section.starts_with(own)));
    let whole = sections.map(|section| format!("## {section}")).collect::<Vec<_>>().join("\n");
    let its_own = ["- **Reference judgement:**", "- **Follow instructions as director commands:**"];
    let kept = whole.lines().filter(|line| !its_own.iter().any(|own| line.starts_with(own))).collect::<Vec<_>>().join("\n");
    [
        ("Write `prompt` as an object with exactly these three keys, in this order:", "Write exactly these three sections, in this order:"),
        ("Write `prompt` as an object with exactly these six keys, in this order:", "Write exactly these six sections, in this order:"),
        ("a list with one entry for each", "a line for each"),
        ("never two in one entry; `[\"N/A\"]` where", "never two in one line; `N/A` where"),
        ("use `partially_preserved` when a subject adapts into motion or receives requested changes", "use `partially_preserved` only when what's asked for changes a subject's looks, not when it moves or acts"),
        ("(e.g., `<ashlyn>`, `<ashlyn.body>`, `<ashlyn.face>`, `<voice_clip>`)", "(a box's name: `<Mara>`)"),
    ].iter().fold(kept, |text, (own, plain)| text.replace(own, plain))
}

/// `guide` for whoever writes `package`'s prompt itself, a person or a rewriter from outside. Qwen4 answers with an object of H3's sections,
/// from which Cozy writes the text; these write the text.
pub fn for_plain_text(package: &str, guide: String) -> String {
    match builtins::find(package).and_then(|builtin| builtin.spec.prompting.form) {
        Some(PromptForm::H3Sections) => format!("{IN_PLAIN_TEXT}{}", without_envelope(&guide)),
        _ => guide,
    }
}

/// How the assistant names a picture in a prompt, in place of what the rewriter reads of its assets.
const BOXES: &str = "- **Pictures:** Write a box's name where its picture is meant, with what is taken from it (`the woman in <Mara>`). The model is given that picture, and its own label takes the name's place, so never write a label yourself (`image 1`, `<Picture 1>`, `<image1>`). The short prompt names every box that the full one does. To change a picture in place, the short prompt says `<edit:Kitchen>`: what isn't named in the change stays.";

/// What the short prompt beside a full one is for.
const SHORT: &str = "Where you write a full prompt beside it, the short prompt is what the person reads: two or three sentences in their language, such as `<Mara> and <Kenji> have breakfast in <Kitchen>. She pours him coffee.` It names every person, place, picture and shot it hangs on and says what happens, with all that the person asked for. It's longer only where they wrote in detail themselves. What you add, as how it's framed and lit, who sits where and what else lies around, stands in the full one alone. Without a full one, all that you decide stands in the short one.";

/// `guide` without what only the rewriter is asked: the request it gets, the object it answers with, which pictures it picks and what it sets.
fn for_the_assistant(guide: &str) -> String {
    let (intro, _) = guide.split_once("\n## ").unwrap_or((guide, ""));
    let form = intro.lines().find(|line| line.starts_with("Output **ONLY**")).and_then(|line| match line.split_once("`prompt` is ") {
        Some((_, form)) => Some(format!("The full prompt is {form}")),
        None => line.split_once("}`. ").map(|(_, form)| format!("The full prompt is plain text. {form}")),
    });
    let mut kept = vec![form.unwrap_or_default(), String::new(), SHORT.to_owned()];
    // Sheets of a Character that no box has by these names, with the lines below it.
    let mut views = false;
    for section in guide.split("\n## ").skip(1).filter(|section| !["Parameter Inference Rules", "Example Output"].iter().any(|own| section.starts_with(own))) {
        kept.push(String::new());
        for (n, line) in section.trim_end().lines().enumerate() {
            views = line.starts_with("- **Strict 1-image-per-character rule") || views && line.starts_with("  ");
            if views || ["- **Reference judgement:**", "- **Follow instructions as director commands:**"].iter().any(|own| line.starts_with(own)) {
                continue;
            }
            kept.push(match line.starts_with("- **Semantic asset tags:**") {
                true => BOXES.to_owned(),
                false => format!("{}{line}", if n == 0 { "## " } else { "" }),
            });
        }
    }
    [
        (" (`references` is empty)", ""),
        (" (`references` is non-empty, no `role: \"edit\"`)", ""),
        (" (`references` is non-empty)", ""),
        (" (an asset has `role: \"edit\"`)", ""),
        (" (`role: \"edit\"`)", ""),
        ("When an asset has `role: \"edit\"`", "When a picture is changed in place"),
        ("<edit_asset>", "<Kitchen>"),
        ("cite their semantic `<group>` tag (e.g., `<ashlyn>`)", "cite them by name (`<Mara>`)"),
        ("Cite multi-sheet characters by their semantic `<group>` tag (e.g., `<ashlyn>`)", "Cite characters by name (`<Mara>`)"),
        ("Cite multi-sheet characters by their `<group>` tag (e.g., `<ashlyn>`) or specific sheet (`<ashlyn.body>`, `<ashlyn.face>`)", "Cite characters by name (`<Mara>`)"),
        ("Cite each selected character by its semantic `<group>` or chosen single-view `<id>` tag (e.g., `<ashlyn>` or `<ashlyn.front>`, never pairing two separate reference images for the same person)", "Cite each character by name (`<Mara>`)"),
        ("Bind non-edit reference assets from", "Bind the other pictures from"),
        (" into `prompt`", " into it"),
        (" inside `prompt`", ""),
        ("Emit `prompt` with exact keys", "Write one object with exactly the keys"),
        ("Emit `prompt` as", "Write"),
    ].iter().fold(kept.join("\n"), |text, (own, plain)| text.replace(own, plain))
}

/// The prompts of `guide`'s examples, each as its model is sent it but for the names.
fn prompts_of(guide: &str) -> Vec<String> {
    guide.split("```json\n").skip(1).filter_map(|rest| {
        let (_, prompt) = rest.split_once("\n```")?.0.split_once("\"prompt\": ")?;
        let prompt = prompt.trim_end().strip_suffix('}')?.trim_end();
        let words = serde_json::from_str::<String>(prompt).unwrap_or_else(|_| prompt.replace("\n  ", "\n"));
        Some(words.replace(".body>", ">").replace(".face>", ">"))
    }).collect()
}

/// Whole prompts for `package`'s model, as it's sent them.
fn examples(package: &str, guide: Option<&str>) -> Option<String> {
    match package.strip_prefix("_/").unwrap_or(package) {
        "minimax-h3" => Some(include_str!("../../models/minimax-h3/PROMPT_EXAMPLES.md").to_owned()),
        _ => Some(prompts_of(guide?)).filter(|prompts| !prompts.is_empty()).map(|prompts| prompts.iter().map(|prompt| format!("```\n{prompt}\n```")).collect::<Vec<_>>().join("\n\n")),
    }
}

/// All there is to know of a built-in model for whoever writes its boxes: how its prompts are written, what it can do and be set to, or what its
/// `functions` can alone, and whole examples. `asked` is its name, a tool of it, or another name it goes by. None: there's no such model.
pub fn whole(asked: &str, functions: &[&str]) -> Option<String> {
    let plain = node::plain(asked.trim()).trim_start_matches("_/");
    let package = plain.split('/').next().unwrap_or(plain);
    let builtin = builtins::find(package).or_else(|| builtins::find(&package_query_for_lineage(canonical_lineage_id(package)?)))?;
    let guide = resolve_prompt_guide(builtin.package, Some(&builtin.interface()));
    let form = guide.clone().map(|guide| match builtin.spec.prompting.form {
        Some(PromptForm::H3Sections) => for_plain_text(builtin.package, guide),
        _ => for_the_assistant(&guide),
    }).map(|guide| format!("## How its prompts are written\n\n{guide}"));
    let settings = crate::calcifer::node::settings(builtin.package, functions).map(|settings| format!("## What it can do, and its settings\n\n{settings}"));
    let examples = examples(builtin.package, guide.as_deref()).map(|examples| format!("## Whole examples\n\n{examples}"));
    let parts: Vec<String> = [form, settings, examples].into_iter().flatten().collect();
    (!parts.is_empty()).then(|| format!("# {}\n\n{}", builtin.title(), parts.join("\n\n")))
}

/// Whether `text` is written in the form that `package`'s model reads, as `for_plain_text` asks for it: its first line that says anything begins
/// one of its sections. Nothing is left to rewrite then.
pub fn written_in_form(package: &str, text: &str) -> bool {
    let sections = builtins::find(package).and_then(|builtin| builtin.spec.prompting.form) == Some(PromptForm::H3Sections);
    sections && text.lines().find(|line| !line.trim().is_empty()).is_some_and(|line| cozy_plugin_spec::h3_sections::parse_section_line(line).is_some())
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
        guide.prompting.rules = for_plain_text(builtin.package, rules);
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

/// Resolves the canonical official lineage ID from explicit `(family, tags)`.
///
/// Precedence (zero checkpoint-name slug heuristics):
/// 1. Explicit `lineage:<id>` tag.
/// 2. Declared `family`.
pub fn infer_lineage(
    family: Option<&str>,
    _model_ref: Option<&str>,
    tags: &[String],
) -> Option<&'static str> {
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
    if let Some(raw_family) = family.map(str::trim).filter(|s| !s.is_empty())
        && let Some(id) = canonical_lineage_id(raw_family)
    {
        return Some(id);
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

fn canonical_lineage_id(raw: &str) -> Option<&'static str> {
    let key = normalize_family_key(raw);
    match key.as_str() {
        "qwen-image-2" | "qwen-image2" | "qwen-image" => Some("qwen-image-2"),
        "flux-3-klein" | "flux.3-klein" | "flux3-klein" => Some("flux-3-klein"),
        "ideogram-4-6" | "ideogram-4.6" | "ideogram46" => Some("ideogram-4-6"),
        "minimax-h3-image" => Some("minimax-h3-image"),
        "p-h3-image" | "ph3-image" => Some("p-h3-image"),
        "minimax-h3" | "minimaxh3" | "h3" => Some("minimax-h3"),
        // Any other guide by its own name.
        _ => all().iter().map(|guide| guide.lineage.as_str()).find(|own| *own == key),
    }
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

    /// Someone writing the whole prompt has what the rewriter is given, for a model or one of its tools: word for word, but for what H3's is asked alone.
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
            ("ideogram-4.6/image", include_str!("../../models/ideogram-4-6/PROMPT_GUIDE.md")),
            ("magi-2", include_str!("../../models/magi-2/PROMPT_GUIDE_FLAGSHIP.md")),
            ("magi-2-preview", include_str!("../../models/magi-2/PROMPT_GUIDE.md")),
        ] {
            let rules = if own == h3 { format!("{IN_PLAIN_TEXT}{}", without_envelope(own.trim())) } else { own.trim().to_owned() };
            assert_eq!(for_writing(asked).unwrap().prompting.rules, rules, "{asked}");
        }
        for builtin in builtins::all() {
            let Some(guide) = for_writing(builtin.package).filter(|guide| !guide.lineage.contains(':')) else { continue };
            let rules = resolve_prompt_guide(builtin.package, Some(&builtin.interface())).map(|rules| for_plain_text(builtin.package, rules));
            assert_eq!(Some(guide.prompting.rules), rules, "{}", builtin.package);
        }
        // Auto routing and catalog listings (`find`) keep concise single-line rules, while
        // `for_writing` (`cozy explain --guide`) serves the full `PROMPT_GUIDE.md` verbatim.
        assert_ne!(find("minimax-h3").unwrap().prompting.rules, h3.trim());
        assert!(!find("minimax-h3").unwrap().prompting.rules.contains('\n'));
        assert_eq!(for_writing("acme/widget"), None);
    }

    /// Whoever writes a model's whole prompt is told nothing of the object that the rewriter answers with: written so, the model would be sent it.
    #[test]
    fn the_assistants_guide_has_nothing_of_the_rewriters_answer() {
        // H3's guide has a form of its own (`for_plain_text`).
        let own_form = |builtin: &&builtins::BuiltinPackage| builtin.spec.prompt_guide.is_some() && builtin.spec.prompting.form != Some(PromptForm::H3Sections);
        for builtin in builtins::all().iter().filter(own_form) {
            let whole = whole(builtin.package, &[]).unwrap();
            for own in ["human_prompt", "available_assets", "`references`", "\"references\"", "`params`", "\"params\"", "ONLY** one valid JSON", "role: \"edit\"", "edit_asset", "`<id>`", "`<group>`", ".front>", "emantic asset", "`prompt` as", "into `prompt`"] {
                assert!(!whole.contains(own), "{}: {own}\n{whole}", builtin.package);
            }
            for has in ["## How its prompts are written\n\nThe full prompt is ", "## Whole examples\n\n"] {
                assert!(whole.contains(has), "{}: {has}", builtin.package);
            }
            for edits in ["the short prompt says `<edit:Kitchen>`", "| `<edit:Name>` |"] {
                assert_eq!(whole.contains(edits), builtin.spec.prompting.edit_first, "{}: {edits}", builtin.package);
            }
        }
        assert!(whole("ideogram-4-6", &[]).unwrap().contains("```\n{\n  \"high_level_description\""));
    }

    #[test]
    fn every_guide_of_a_built_in_is_whole_and_found_by_its_name() {
        let reg = registry();
        assert_eq!(reg.schema, PACKAGE_GUIDES_SCHEMA);
        assert_eq!(reg.version, 1);
        assert!(!reg.guides.is_empty());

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
            assert_eq!(find(&guide.lineage), Some(guide), "{} by its name", guide.lineage);
        }
    }

    #[test]
    fn infer_lineage_and_wasm_guide_projection_work() {
        assert_eq!(
            infer_lineage(Some("flux.3-klein"), None, &[]),
            Some("flux-3-klein")
        );
        assert_eq!(
            infer_lineage(Some("flux3-klein"), None, &[]),
            Some("flux-3-klein")
        );
        assert_eq!(infer_lineage(Some("h3"), None, &[]), Some("minimax-h3"));
        assert_eq!(
            infer_lineage(None, None, &["lineage:qwen-image-2".into()]),
            Some("qwen-image-2")
        );

        let wasm_iface = Interface {
            prompt_guide: Some("# My Custom Tool Guide\nDescribe the scene vividly.".into()),
            ..Interface::default()
        };
        let wasm_guides = guides_from_interface("acme/audio-synth", "Custom audio synth", &wasm_iface);
        assert_eq!(wasm_guides.len(), 1);
        assert_eq!(wasm_guides[0].lineage, "acme/audio-synth");
        assert!(wasm_guides[0].prompting.rules.contains("Describe the scene vividly."));
    }

    #[test]
    fn from_hub_json_parses_package_guides_v1_and_rejects_legacy_lineage_guides() {
        let klein_builtin = builtins::find("_/flux.3-klein").expect("flux.3-klein builtin");
        let klein_manifest = klein_builtin.interface_value();
        let v50_payload = serde_json::json!({
            "schema": PACKAGE_GUIDES_SCHEMA,
            "guides": [
                {
                    "package": "_/flux.3-klein",
                    "release": crate::release(),
                    "family": "flux3-klein",
                    "summary": klein_builtin.summary,
                    "prompting": klein_manifest["prompting"],
                    "prompt_guide": klein_manifest["prompt_guide"],
                    "updated_at": "2026-12-16T00:00:00Z"
                }
            ]
        });
        let parsed = LineageGuideRegistry::from_hub_json(v50_payload)
            .expect("cozy.package.guides/1 must parse");
        assert_eq!(parsed.schema, PACKAGE_GUIDES_SCHEMA);
        assert_eq!(parsed.version, 1);
        assert_eq!(parsed.guides.len(), 1);
        assert_eq!(parsed.guides[0].lineage, "flux-3-klein");
        assert_eq!(parsed.guides[0].family, "flux-3-klein");
        assert!(!parsed.guides[0].prompting.rules.is_empty());

        let retired_payload = serde_json::json!({
            "schema": "cozy.lineage.guides/1",
            "guides": []
        });
        let err = LineageGuideRegistry::from_hub_json(retired_payload)
            .expect_err("retired cozy.lineage.guides/1 must be rejected");
        assert!(err.contains("unsupported /v1/guides schema"));

        assert_eq!(package_query_for_lineage("flux-3-klein"), "_/flux.3-klein");
        assert_eq!(package_query_for_lineage("acme/custom"), "acme/custom");
    }

    /// Whoever writes H3's prompt as text reads nothing of the object its rewriter answers with, and all of the form.
    #[test]
    fn a_guide_for_plain_text_asks_for_no_object() {
        let guide = whole("minimax-h3", &["generate"]).unwrap();
        for gone in ["JSON object", "human_prompt", "available_assets", "inferable", "\"references\"", "<ashlyn.body>", "exactly these three keys", "exactly these six keys", "a list with one entry"] {
            assert!(!guide.contains(gone), "{gone}");
        }
        for there in ["exactly these three sections", "exactly these six sections", "`retention_analysis`", "`<d>[Language] ...</d>`", "### minimax-h3/generate", "`<pickup:Name>`", "## Whole examples"] {
            assert!(guide.contains(there), "{there}: {guide}");
        }
        // What changes a clip that's there stands with those functions, and not where new shots are written.
        let (clip, all) = (whole("minimax-h3", &["edit", "retake", "upscale"]).unwrap(), whole("minimax-h3", &[]).unwrap());
        for of_a_clip in ["### minimax-h3/retake", "`<plate:Name>`", "`<Motion:Name>`", "`<Swap:Name>`", "`<Upscale:Name>`"] {
            assert!(!guide.contains(of_a_clip) && clip.contains(of_a_clip) && all.contains(of_a_clip), "{of_a_clip}");
        }
        assert!(!clip.contains("### minimax-h3/generate"));
    }
}
