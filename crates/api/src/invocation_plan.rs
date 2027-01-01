//! Unified 3-stage enhanced model-call IR (`cl-1851`):
//!
//! - **Stage 1 ([`PromptBundle`]):** Model-agnostic human prompt + semantic [`AvailableAsset`]
//!   identities (`ashlyn.body`, `ashlyn.face`, `beach_photo`) + locked & inferable parameters +
//!   reference modality limits.
//! - **Stage 2 ([`InvocationPlan`]):** Single uniform IR (`{ references, params, prompt }`) emitted
//!   by Qwen-4 / Official / custom enhancers.
//! - **Stage 3 helpers ([`resolve_plan_references`], [`expand_semantic_tags`]):** Allowlist
//!   validation, Qwen-4 reference-judgement freedom (zero forced inclusion of optional assets),
//!   `locked_edit`/`locked_include` enforcement, implicit-citation safety net, and deterministic
//!   semantic `<id>` / `<group>` tag expansion across both text and nested JSON leaf strings.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use cozy_model_catalog::models::minimax_h3::subjects as six_section;
pub use cozy_plugin_spec::{PromptBody, PromptForm, PromptFormKind};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::{
    canonical_prompt::EnhancerMode,
    interface::{Callable, PromptSpec},
    param_inference::InferableParamSpec,
};

fn default_true() -> bool {
    true
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Canonical match key for semantic asset IDs and group names: case-insensitive, `_` and `-`
/// folded to space, whitespace collapsed, dots `.` preserved (so 2-dot Character Look IDs like
/// `"ashlyn.winter.body"` match cleanly without `graph::mention`).
pub fn asset_key(name: &str) -> String {
    name.replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Semantic role of one [`AvailableAsset`] in a [`PromptBundle`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetRole {
    /// Explicit in-place edit target (`<Edit:Photo>`, `<Edit:Video1>`). Anchored as slot 1.
    Edit,
    /// Full-body turnaround sheet of a `<Character>` node.
    CharacterBody,
    /// Face / expression sheet of a `<Character>` node.
    CharacterFace,
    /// General image / video / audio reference (`<Ref>`).
    #[default]
    Reference,
    /// Video start keyframe.
    FirstFrame,
    /// Video end keyframe.
    LastFrame,
    /// Video pinned keyframe.
    Keyframe,
    /// Audio track or voice timbre reference.
    Audio,
}

impl AssetRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Edit => "edit",
            Self::CharacterBody => "character_body",
            Self::CharacterFace => "character_face",
            Self::Reference => "reference",
            Self::FirstFrame => "first_frame",
            Self::LastFrame => "last_frame",
            Self::Keyframe => "keyframe",
            Self::Audio => "audio",
        }
    }

    /// Downstream wire role string (`"edit"` or `"reference"`, preserving `"first_frame"` /
    /// `"last_frame"` / `"audio"` when applicable).
    pub const fn wire_role(self) -> &'static str {
        match self {
            Self::Edit => "edit",
            Self::CharacterBody | Self::CharacterFace | Self::Reference => "reference",
            Self::FirstFrame => "first_frame",
            Self::LastFrame => "last_frame",
            Self::Keyframe => "keyframe",
            Self::Audio => "audio",
        }
    }

    pub fn from_str_lenient(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "edit" => Self::Edit,
            "character_body" | "body" => Self::CharacterBody,
            "character_face" | "face" => Self::CharacterFace,
            "first_frame" | "first-frame" => Self::FirstFrame,
            "last_frame" | "last-frame" => Self::LastFrame,
            "keyframe" => Self::Keyframe,
            "audio" => Self::Audio,
            _ => Self::Reference,
        }
    }
}

/// Model reference modality caps and required minimums enforced across Stage 2A (grammar/retry)
/// and Stage 3 (binding).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefLimits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_total: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_images: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_videos: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_audios: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total: Option<usize>,
}

/// Whether `edit_mode` on `minimax-h3/edit` requires at least one donor/subject reference image
/// in `prompt.references` (never runnable with 0 references).
pub fn edit_mode_requires_reference(edit_mode: Option<&str>) -> bool {
    edit_mode.is_some_and(|mode| {
        matches!(
            mode.trim().to_ascii_lowercase().replace('-', "_").as_str(),
            "character_swap" | "body_swap" | "head_swap" | "motion_transfer"
        )
    })
}

/// Effective required reference minimum for `bundle`, also honoring an inferred `edit` mode
/// chosen inside `inferred_params` (e.g. when Qwen-4 picks `character_swap`, `head_swap`, or
/// `motion_transfer` on `minimax-h3/edit` while the caller left `edit` unset).
pub fn effective_min_references(
    bundle: &PromptBundle,
    inferred_params: &BTreeMap<String, Value>,
) -> Option<usize> {
    let mut min = bundle
        .ref_limits
        .as_ref()
        .and_then(|l| l.min_total)
        .filter(|&m| m > 0);
    let target = bundle
        .target_model
        .trim()
        .strip_prefix("_/")
        .unwrap_or(bundle.target_model.trim());
    let inferred_edit = inferred_params.get("edit").and_then(Value::as_str);
    if target == "minimax-h3/edit" && edit_mode_requires_reference(inferred_edit) {
        min = Some(min.unwrap_or(1).max(1));
    }
    min
}

impl RefLimits {
    /// Derive the effective reference modality limits for `(package, callable, prompt_spec)`.
    pub fn for_callable(
        package: &str,
        callable: &Callable,
        prompt_spec: Option<&PromptSpec>,
    ) -> Option<Self> {
        Self::for_callable_with_edit_mode(package, callable, prompt_spec, None)
    }

    /// Derive the effective reference modality limits including edit-mode minimum requirements
    /// (e.g. `minimax-h3/edit` `character_swap`/`head_swap`/`motion_transfer` and `orbit` `min: 1`).
    pub fn for_callable_with_edit_mode(
        package: &str,
        callable: &Callable,
        prompt_spec: Option<&PromptSpec>,
        edit_mode: Option<&str>,
    ) -> Option<Self> {
        let short = package.trim().strip_prefix("_/").unwrap_or(package.trim());
        let mut min_total = prompt_spec.and_then(|s| s.min).filter(|&m| m > 0);
        if short == "minimax-h3"
            && callable.name == "edit"
            && edit_mode_requires_reference(edit_mode)
        {
            min_total = Some(min_total.unwrap_or(1).max(1));
        }
        if short == "minimax-h3" && callable.name != "orbit" {
            return Some(Self {
                min_total,
                max_images: Some(six_section::H3_MAX_IMAGE_REFERENCES),
                max_videos: Some(six_section::H3_MAX_VIDEO_REFERENCES),
                max_audios: Some(six_section::H3_MAX_AUDIO_REFERENCES),
                max_total: Some(six_section::H3_MAX_REFERENCES),
            });
        }
        let max_total = prompt_spec.and_then(|s| s.max);
        let kinds = prompt_spec.map(|s| s.kinds()).unwrap_or(&[]);
        let max_images = max_total.filter(|_| kinds.iter().any(|k| k == "image"));
        let max_videos = max_total.filter(|_| kinds.iter().any(|k| k == "video"));
        let max_audios = max_total.filter(|_| kinds.iter().any(|k| k == "audio"));
        if min_total.is_none()
            && max_total.is_none()
            && max_images.is_none()
            && max_videos.is_none()
            && max_audios.is_none()
        {
            return None;
        }
        Some(Self {
            min_total,
            max_images,
            max_videos,
            max_audios,
            max_total,
        })
    }

    /// Validate selected prompt references against these modality caps and required minimums.
    pub fn validate(&self, selected: &[&AvailableAsset]) -> Result<(), String> {
        self.validate_with_available(selected, usize::MAX)
    }

    /// Validate selected prompt references against modality caps, enforcing `min_total` whenever
    /// at least `min_total` selectable assets were offered in `available_assets`.
    pub fn validate_with_available(
        &self,
        selected: &[&AvailableAsset],
        available_selectable: usize,
    ) -> Result<(), String> {
        let (mut images, mut videos, mut audios, mut total) = (0usize, 0usize, 0usize, 0usize);
        for asset in selected {
            if asset.slot_only {
                continue;
            }
            total += 1;
            match asset.kind.to_ascii_lowercase().as_str() {
                "image" => images += 1,
                "video" => videos += 1,
                "audio" => audios += 1,
                _ => {}
            }
        }
        if let Some(min) = self.min_total
            && available_selectable >= min
            && total < min
        {
            return Err(format!(
                "selected {total} reference{}, below required minimum of {min}",
                if total == 1 { "" } else { "s" }
            ));
        }
        if let Some(max) = self.max_images
            && images > max
        {
            return Err(format!("selected {images} images, exceeding model limit of {max}"));
        }
        if let Some(max) = self.max_videos
            && videos > max
        {
            return Err(format!("selected {videos} videos, exceeding model limit of {max}"));
        }
        if let Some(max) = self.max_audios
            && audios > max
        {
            return Err(format!("selected {audios} audio clips, exceeding model limit of {max}"));
        }
        if let Some(max) = self.max_total
            && total > max
        {
            return Err(format!("selected {total} references, exceeding model limit of {max}"));
        }
        Ok(())
    }
}

/// One semantic asset offered to Stage 2A (Qwen-4) / Stage 2B (direct-send) and bound in Stage 3.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvailableAsset {
    /// Stable semantic ID addressed by Qwen-4 and `<Mention>`s (e.g. `"ashlyn.body"`,
    /// `"ashlyn.face"`, `"ashlyn.winter.body"`, `"beach_photo"`, `"song1"`).
    pub id: String,
    /// Optional parent group name for multi-sheet characters (e.g. `"ashlyn"` or `"ashlyn.winter"`),
    /// so writing `<ashlyn>` expands cleanly to whichever sheets of `ashlyn` were selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// `"image"`, `"video"`, or `"audio"`.
    pub kind: String,
    /// Semantic role giving Qwen-4 clear context on what this asset represents.
    #[serde(default)]
    pub role: AssetRole,
    /// Content-addressed digest (`sha256:<hex>`) or staged handle.
    pub asset: String,
    /// Character description or visual caption so Qwen-4 sees both pixels and appearance text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// True when the user explicitly mentioned this asset (or its group) in `human_prompt`.
    #[serde(default = "default_true")]
    pub mentioned: bool,
    /// True only when the user explicitly pinned an in-place edit plate (`<Edit:Photo>`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub locked_edit: bool,
    /// True when the user explicitly pinned this asset via `<Face:ashlyn>` or UI **Include**.
    #[serde(default, skip_serializing_if = "is_false")]
    pub locked_include: bool,
    /// True for top-level slot attachments (`first_frame`, `last_frame`, video `plate`, upscale `image`)
    /// shown to Qwen-4 for visual context without being inserted into `prompt.references[]`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub slot_only: bool,
    /// Optional asset semantic category (`"character"`, `"prop"`, `"environment"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_type: Option<String>,
    /// Optional downstream metadata forwarded onto the bound reference object (never shown to Qwen-4).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
    /// Optional caller-supplied raw reference JSON object preserved verbatim across Stage 3 binding
    /// (`cl-1851`), so model-specific fields (`voice_owner`, `use_audio`, `began_s`, `box`, etc.)
    /// and absent `key` / `type` fields survive prompt rewriting intact. Never sent to Qwen-4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_ref: Option<Map<String, Value>>,
}

impl AvailableAsset {
    /// Whether this asset may be selected/pruned in `prompt.references[]`.
    pub fn is_selectable_reference(&self) -> bool {
        !self.slot_only
    }
}

/// Stage 1: Model-agnostic semantic request bundle passed to Stage 2A (Qwen-4) or Stage 2B (direct).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromptBundle {
    /// Raw human prompt preserving semantic mentions (`<ashlyn>`, `<Edit:Photo>`), NOT yet
    /// rewritten to raw `"image 1"` / `"<Picture 1>"` slot strings.
    pub human_prompt: String,
    /// All assets Qwen-4 may view and choose from (ordered deterministically; Characters preserve
    /// RC's `face` before `body` order).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub available_assets: Vec<AvailableAsset>,
    /// Target model identifier (`"ideogram-4-6/generate"`, `"flux.3-klein/image"`, etc.).
    pub target_model: String,
    /// Model's declared output form (`Words`, `Json`, `H3Sections`).
    #[serde(default)]
    pub prompt_form: PromptFormKind,
    /// Explicit user-locked invocation parameters (never overwritten by Qwen-4).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub locked_params: BTreeMap<String, Value>,
    /// User-unset parameters Qwen-4 may infer (`xs-291`, `cl-1844`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inferable_params: Vec<InferableParamSpec>,
    /// Model reference modality caps so Qwen-4 never exceeds what the target model accepts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_limits: Option<RefLimits>,
    /// Optional video-plate edit mode when editing a video plate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_mode: Option<String>,
    /// Optional negative prompt authored by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Optional target aspect ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    /// Optional target clip duration in seconds for video models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f64>,
    /// Optional target audio-synthesis flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generate_audio: Option<bool>,
    /// Optional source-audio conditioning flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hear_source_audio: Option<bool>,
    /// What the shots before this one really showed, as notes (cl-1952): only for who writes the prompt, never for its model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shots_before: Option<String>,
}

impl PromptBundle {
    /// Deterministic memoization cache key covering the full semantic bundle, mode, and guide.
    pub fn cache_key(&self, mode: &EnhancerMode, guide_sha256: &str) -> String {
        let mut normalized = self.clone();
        for asset in &mut normalized.available_assets {
            asset.raw_ref = None;
        }
        normalized.duration_s = normalized
            .duration_s
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| f64::from_bits(d.to_bits()));
        let envelope = json!({
            "v": 3,
            "target_model": self.target_model.trim(),
            "mode": mode.as_str(),
            "bundle": &normalized,
            "guide_sha256": guide_sha256,
        });
        let mut hasher = Sha256::new();
        hasher.update(envelope.to_string().as_bytes());
        hex::encode(hasher.finalize())
    }

    /// Look up one selectable (non-`slot_only`) available asset by normalized [`asset_key`].
    /// Skipping `slot_only` entries ensures synthetic context slots (`plate`, `first_frame`,
    /// `last_frame`, `source_image`) can never shadow a user reference of the same name.
    pub fn find_asset(&self, id: &str) -> Option<&AvailableAsset> {
        let wanted = asset_key(id);
        self.available_assets
            .iter()
            .find(|a| a.is_selectable_reference() && asset_key(&a.id) == wanted)
    }

    /// Whether a context-only (`slot_only: true`) asset matches `id` by normalized [`asset_key`].
    pub fn has_slot_only_asset(&self, id: &str) -> bool {
        let wanted = asset_key(id);
        self.available_assets
            .iter()
            .any(|a| a.slot_only && asset_key(&a.id) == wanted)
    }

    /// All selectable (non-slot-only) assets whose `group` matches `group_name`.
    pub fn group_assets(&self, group_name: &str) -> Vec<&AvailableAsset> {
        let wanted = asset_key(group_name);
        self.available_assets
            .iter()
            .filter(|a| {
                a.is_selectable_reference()
                    && a.group.as_deref().is_some_and(|g| asset_key(g) == wanted)
            })
            .collect()
    }

    /// Selectable reference asset IDs in deterministic bundle order.
    pub fn selectable_asset_ids(&self) -> Vec<&str> {
        self.available_assets
            .iter()
            .filter(|a| a.is_selectable_reference())
            .map(|a| a.id.as_str())
            .collect()
    }

    /// Whether any asset in the bundle is an edit target.
    pub fn has_edit(&self) -> bool {
        self.available_assets
            .iter()
            .any(|a| a.locked_edit || a.role == AssetRole::Edit)
    }

    /// Whether any selectable reference is locked (`locked_edit` or `locked_include`).
    pub fn has_locked_selectable_ref(&self) -> bool {
        self.available_assets
            .iter()
            .any(|a| a.is_selectable_reference() && (a.locked_edit || a.locked_include))
    }

    /// When a tool or edit mode requires at least `min_total >= 1` prompt references (e.g.
    /// `minimax-h3/edit` `character_swap`/`head_swap`/`motion_transfer`, or `orbit` `min: 1`)
    /// and the bundle offers strictly 1 selectable reference, pin `locked_include = true` on that
    /// sole reference so Qwen-4 cannot drop it.
    pub fn lock_required_single_reference(&mut self) {
        let Some(min) = self.ref_limits.as_ref().and_then(|l| l.min_total) else {
            return;
        };
        if min == 0 {
            return;
        }
        let selectable: Vec<usize> = self
            .available_assets
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.is_selectable_reference().then_some(i))
            .collect();
        if selectable.len() == 1 {
            self.available_assets[selectable[0]].locked_include = true;
        }
    }
}

/// One asset selected in [`InvocationPlan::references`].
///
/// Accepts BOTH bare string shorthand (`"ashlyn.body"`) AND structured object form
/// (`{"id": "ashlyn.body", "role": "reference"}`) during JSON deserialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SelectedRef {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

impl SelectedRef {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            role: None,
        }
    }
}

impl<'de> Deserialize<'de> for SelectedRef {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Bare(String),
            Obj {
                id: String,
                #[serde(default)]
                role: Option<String>,
            },
        }
        match Wire::deserialize(deserializer)? {
            Wire::Bare(id) => Ok(Self {
                id: id.trim().to_owned(),
                role: None,
            }),
            Wire::Obj { id, role } => Ok(Self {
                id: id.trim().to_owned(),
                role: role
                    .map(|r| r.trim().to_owned())
                    .filter(|r| !r.is_empty()),
            }),
        }
    }
}

/// Stage 2 unified IR emitted by prompt enhancers (`cl-1851`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InvocationPlan {
    /// Ordered subset of `available_assets` chosen for this model invocation.
    /// - `Some(vec)` respects Qwen-4's judgement (down to `[]`), excluding non-locked omitted assets.
    /// - `None` (legacy external `.wasm` / official upsampler) defaults to all `mentioned` assets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<Vec<SelectedRef>>,
    /// What the words ask for where they don't say it by a keyword (`cl-1912`). None: a new video or picture, or nothing was left to choose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<crate::workflow::WorkflowChoice>,
    /// Inferred parameter overrides for user-unset `inferable_params`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
    /// Model-ready prompt body in the model's `PromptForm` (`Words`, `Json`, or `H3Sections`),
    /// referencing selected assets via clean semantic `<id>` or `<group>` tags.
    pub prompt: PromptBody,
}

/// Outcome of validating and resolving `plan.references` against `bundle.available_assets`.
#[derive(Clone, Debug)]
pub struct ResolvedReferences<'a> {
    /// Ordered kept prompt-reference assets with their effective wire role override (if any).
    pub selected: Vec<(&'a AvailableAsset, Option<String>)>,
    /// Canonical IDs of kept prompt references (in selected order).
    pub selected_ids: Vec<String>,
    /// Canonical IDs of offered selectable assets omitted by Qwen-4 (never forced back in!).
    pub omitted_ids: Vec<String>,
    /// Unknown IDs named in `plan.references` that do not exist in `bundle.available_assets`.
    pub unknown_ids: Vec<String>,
    /// Optional modality limit violation diagnostic (used for Stage 2A retry).
    pub exceeded_limits: Option<String>,
}

/// Strip an optional `edit:` / `face:` / `ref:` role prefix from a tag's inner text.
fn strip_semantic_prefix(inner: &str) -> &str {
    if let Some((prefix, rest)) = inner.split_once(':')
        && matches!(
            prefix.trim().to_ascii_lowercase().as_str(),
            "edit" | "face" | "ref"
        )
    {
        return rest.trim();
    }
    inner.trim()
}

/// Extract all `<...>` tag bodies appearing anywhere inside `body` (text or JSON string leaves).
fn collect_cited_tags(body: &PromptBody) -> Vec<String> {
    let mut tags = Vec::new();
    body.visit_strings(&mut |text| {
        let mut at = 0;
        while let Some(rel_open) = text[at..].find('<') {
            let open = at + rel_open;
            let after_open = open + 1;
            let Some(rel_end) = text[after_open..].find(['<', '>', '\n']) else {
                break;
            };
            let end = after_open + rel_end;
            if text.as_bytes()[end] == b'>' {
                let inner = text[after_open..end].trim();
                if !inner.is_empty() {
                    tags.push(inner.to_owned());
                }
                at = end + 1;
            } else {
                at = after_open;
            }
        }
    });
    tags
}

/// Stage 3 reference resolution & allowlist guard shared by Stage 2A (validation/retry) and Stage 3
/// (deterministic binding).
///
/// Invariants:
/// 1. Security allowlist: every ID must resolve in `bundle.available_assets` (by exact ID or group);
///    unknown IDs are reported in `unknown_ids` and never bound.
/// 2. Qwen-4 judgement freedom (zero forced inclusion): non-locked assets omitted from
///    `Some(refs)` stay omitted and are recorded in `omitted_ids`.
/// 3. Locked guards: `locked_edit` is guaranteed at slot 0 (`role: Some("edit")`); `locked_include`
///    assets are guaranteed present.
/// 4. Implicit-citation safety net: if `plan.prompt` explicitly cites `<id>` or `<group>` from
///    `available_assets` while forgetting to list it in `references[]`, auto-include it.
/// 5. Legacy `references: None` fallback: keeps all `mentioned || locked_edit || locked_include`
///    selectable assets in bundle order.
pub fn resolve_plan_references<'a>(
    bundle: &'a PromptBundle,
    plan_refs: Option<&[SelectedRef]>,
    prompt_body: &PromptBody,
) -> ResolvedReferences<'a> {
    let mut selected: Vec<(&'a AvailableAsset, Option<String>)> = Vec::new();
    let mut seen_keys: BTreeSet<String> = BTreeSet::new();
    let mut unknown_ids: Vec<String> = Vec::new();

    let push_asset = |asset: &'a AvailableAsset,
                      role_override: Option<String>,
                      selected: &mut Vec<(&'a AvailableAsset, Option<String>)>,
                      seen_keys: &mut BTreeSet<String>| {
        if !asset.is_selectable_reference() {
            return;
        }
        let key = asset_key(&asset.id);
        if seen_keys.insert(key) {
            selected.push((asset, role_override));
        }
    };

    match plan_refs {
        None => {
            for asset in &bundle.available_assets {
                if asset.is_selectable_reference()
                    && (asset.mentioned || asset.locked_edit || asset.locked_include)
                {
                    push_asset(asset, None, &mut selected, &mut seen_keys);
                }
            }
        }
        Some(refs) => {
            for item in refs {
                let raw_id = strip_semantic_prefix(&item.id);
                if raw_id.is_empty() {
                    continue;
                }
                if let Some(asset) = bundle.find_asset(raw_id) {
                    push_asset(asset, item.role.clone(), &mut selected, &mut seen_keys);
                    continue;
                }
                let group_members = bundle.group_assets(raw_id);
                if !group_members.is_empty() {
                    for member in group_members {
                        push_asset(member, item.role.clone(), &mut selected, &mut seen_keys);
                    }
                    continue;
                }
                if bundle.has_slot_only_asset(raw_id) {
                    continue;
                }
                if !unknown_ids.iter().any(|u| u == &item.id) {
                    unknown_ids.push(item.id.clone());
                }
            }

            // Implicitly cited tags safety net: if Qwen-4 explicitly wrote `<id>` (or `<group>`
            // when none of that group's assets were already selected) inside `prompt` but forgot to
            // add it to `references[]`, auto-include it from `available_assets`.
            for raw_tag in collect_cited_tags(prompt_body) {
                let target = strip_semantic_prefix(&raw_tag);
                if let Some(asset) = bundle.find_asset(target) {
                    push_asset(asset, None, &mut selected, &mut seen_keys);
                    continue;
                }
                let group_members = bundle.group_assets(target);
                if !group_members.is_empty() {
                    let any_group_already_selected = group_members
                        .iter()
                        .any(|m| seen_keys.contains(&asset_key(&m.id)));
                    if !any_group_already_selected {
                        for member in group_members {
                            push_asset(member, None, &mut selected, &mut seen_keys);
                        }
                    }
                }
            }
        }
    }

    // Enforce locked_include guards (preserving bundle order for newly ensured items).
    for asset in &bundle.available_assets {
        if asset.is_selectable_reference() && asset.locked_include && !asset.locked_edit {
            push_asset(asset, None, &mut selected, &mut seen_keys);
        }
    }

    // Enforce locked_edit guard: always present and anchored at index 0 with role "edit".
    if let Some(edit_asset) = bundle
        .available_assets
        .iter()
        .find(|a| a.is_selectable_reference() && a.locked_edit)
    {
        let edit_key = asset_key(&edit_asset.id);
        if let Some(pos) = selected
            .iter()
            .position(|(a, _)| asset_key(&a.id) == edit_key)
        {
            selected[pos].1 = Some("edit".to_owned());
            if pos > 0 {
                selected[..=pos].rotate_right(1);
            }
        } else {
            seen_keys.insert(edit_key);
            selected.insert(0, (edit_asset, Some("edit".to_owned())));
        }
    }

    let selected_ids: Vec<String> = selected.iter().map(|(a, _)| a.id.clone()).collect();
    let omitted_ids: Vec<String> = bundle
        .available_assets
        .iter()
        .filter(|a| a.is_selectable_reference() && !seen_keys.contains(&asset_key(&a.id)))
        .map(|a| a.id.clone())
        .collect();

    let selected_assets_only: Vec<&AvailableAsset> = selected.iter().map(|(a, _)| *a).collect();
    let available_selectable = bundle.selectable_asset_ids().len();
    let exceeded_limits = bundle
        .ref_limits
        .as_ref()
        .and_then(|limits| {
            limits
                .validate_with_available(&selected_assets_only, available_selectable)
                .err()
        });

    ResolvedReferences {
        selected,
        selected_ids,
        omitted_ids,
        unknown_ids,
        exceeded_limits,
    }
}

/// Returns every selected asset whose semantic `<id>` (or parent `<group>`) is missing from
/// `body`. Used by Stage 2A to verify Qwen-4 actually cited every reference it chose in
/// `plan.references` (and retry with the exact missing tag(s) if any were omitted).
pub fn missing_selected_tags(selected: &[&AvailableAsset], body: &PromptBody) -> Vec<String> {
    if selected.is_empty() {
        return Vec::new();
    }
    let cited_keys: BTreeSet<String> = collect_cited_tags(body)
        .into_iter()
        .map(|raw| asset_key(strip_semantic_prefix(&raw)))
        .filter(|k| !k.is_empty())
        .collect();
    let mut missing = Vec::new();
    for asset in selected {
        if !asset.is_selectable_reference() {
            continue;
        }
        let id_cited = cited_keys.contains(&asset_key(&asset.id));
        let group_cited = asset
            .group
            .as_deref()
            .is_some_and(|g| cited_keys.contains(&asset_key(g)));
        if !id_cited && !group_cited {
            let tag = format!("<{}>", asset.id);
            if !missing.contains(&tag) {
                missing.push(tag);
            }
        }
    }
    missing
}

fn join_labels_naturally(labels: &[String]) -> String {
    match labels {
        [] => String::new(),
        [only] => only.clone(),
        [first, second] => format!("{first} and {second}"),
        many => {
            let (head, last) = many.split_at(many.len() - 1);
            format!("{}, and {}", head.join(", "), last[0])
        }
    }
}

fn omitted_fallback_phrase(name: &str, description: Option<&str>) -> String {
    let clean_name = name
        .split(['.', ':'])
        .next()
        .unwrap_or(name)
        .replace(['_', '-'], " ");
    let mut chars = clean_name.chars();
    let titled = match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect::<String>(),
        None => clean_name,
    };
    if let Some(desc) = description.map(str::trim).filter(|d| !d.is_empty() && d.len() <= 80) {
        format!("{titled} ({desc})")
    } else {
        titled
    }
}

/// Stage 3 deterministic semantic tag expansion: replaces every `<id>` or `<group>` (including
/// `<edit:id>`, `<face:group>`, `<ref:id>`) in `body` (walking leaf strings cleanly inside
/// `PromptBody::JsonObject` without touching JSON keys!) with the target model's exact native
/// label(s) from `label_by_id`.
///
/// - Single selected asset `<ashlyn.body>` -> `image 1` (or `<image1>` / `<Picture 1>`)
/// - Group `<ashlyn>` with 2 selected sheets -> `image 1 and image 2`
/// - Group `<ashlyn>` with 1 selected sheet (face omitted) -> `image 1`
/// - Omitted asset/group -> clean plain name/description fallback so raw `<ashlyn>` never leaks
/// - Native labels (`<Picture 1>`, `<image1>`, `<Subject 1>`, `<d>`, `</d>`) or unknown tags ->
///   left untouched.
pub fn expand_semantic_tags(
    body: &mut PromptBody,
    bundle: &PromptBundle,
    selected_order: &[&AvailableAsset],
    label_by_id: &HashMap<String, String>,
) {
    // Pre-index normalized selectable asset ID -> label and normalized group -> ordered selected labels.
    // Skip `slot_only` entries so synthetic context slots can never shadow a user reference of the same name.
    let mut label_by_key: HashMap<String, &str> = HashMap::new();
    let mut asset_by_key: HashMap<String, &AvailableAsset> = HashMap::new();
    for asset in &bundle.available_assets {
        if !asset.is_selectable_reference() {
            continue;
        }
        let key = asset_key(&asset.id);
        asset_by_key.insert(key.clone(), asset);
        if let Some(label) = label_by_id.get(&asset.id) {
            label_by_key.insert(key, label.as_str());
        }
    }

    let mut group_labels: HashMap<String, Vec<String>> = HashMap::new();
    let mut group_meta: HashMap<String, (String, Option<String>)> = HashMap::new();
    for asset in &bundle.available_assets {
        if !asset.is_selectable_reference() {
            continue;
        }
        if let Some(group) = &asset.group {
            let gkey = asset_key(group);
            group_meta
                .entry(gkey)
                .or_insert_with(|| (group.clone(), asset.description.clone()));
        }
    }
    for asset in selected_order {
        if let Some(group) = &asset.group
            && let Some(label) = label_by_id.get(&asset.id)
        {
            group_labels
                .entry(asset_key(group))
                .or_default()
                .push(label.clone());
        }
    }

    body.map_strings(&mut |text| {
        if !text.contains('<') {
            return text.to_owned();
        }
        let mut out = String::with_capacity(text.len());
        let mut from = 0usize;
        let mut at = 0usize;
        while let Some(rel_open) = text[at..].find('<') {
            let open = at + rel_open;
            let after_open = open + 1;
            let Some(rel_end) = text[after_open..].find(['<', '>', '\n']) else {
                break;
            };
            let end = after_open + rel_end;
            if text.as_bytes()[end] != b'>' {
                at = after_open;
                continue;
            }
            let inner = &text[after_open..end];
            let target = strip_semantic_prefix(inner);
            let key = asset_key(target);
            let replacement: Option<String> = if let Some(&label) = label_by_key.get(&key) {
                Some(label.to_owned())
            } else if let Some(labels) = group_labels.get(&key) {
                Some(join_labels_naturally(labels))
            } else if let Some(omitted_asset) = asset_by_key.get(&key) {
                if omitted_asset.slot_only {
                    // Slot-only asset (e.g. first_frame/plate): leave untouched if unlabelled.
                    None
                } else {
                    Some(omitted_fallback_phrase(
                        omitted_asset.group.as_deref().unwrap_or(&omitted_asset.id),
                        omitted_asset.description.as_deref(),
                    ))
                }
            } else if let Some((group_name, desc)) = group_meta.get(&key) {
                Some(omitted_fallback_phrase(group_name, desc.as_deref()))
            } else {
                None
            };

            if let Some(rep) = replacement {
                out.push_str(&text[from..open]);
                out.push_str(&rep);
                from = end + 1;
                at = end + 1;
            } else {
                at = end + 1;
            }
        }
        out.push_str(&text[from..]);
        out
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_character_bundle() -> PromptBundle {
        PromptBundle {
            human_prompt: "<ashlyn> walking along a sunlit cedar boardwalk".into(),
            available_assets: vec![
                AvailableAsset {
                    id: "ashlyn.body".into(),
                    group: Some("ashlyn".into()),
                    kind: "image".into(),
                    role: AssetRole::CharacterBody,
                    asset: "sha256:bbbb".into(),
                    description: Some("Full-body studio sheet of Ashlyn".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: Some("character".into()),
                    metadata: Map::new(),
                    raw_ref: None,
                },
                AvailableAsset {
                    id: "ashlyn.face".into(),
                    group: Some("ashlyn".into()),
                    kind: "image".into(),
                    role: AssetRole::CharacterFace,
                    asset: "sha256:aaaa".into(),
                    description: Some("Face expression sheet of Ashlyn".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: Some("character".into()),
                    metadata: Map::new(),
                    raw_ref: None,
                },
            ],
            target_model: "ideogram-4-6/generate".into(),
            prompt_form: PromptFormKind::Json,
            locked_params: BTreeMap::new(),
            inferable_params: vec![],
            ref_limits: Some(RefLimits {
                min_total: None,
                max_images: Some(10),
                max_videos: None,
                max_audios: None,
                max_total: Some(10),
            }),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            shots_before: None,
        }
    }

    #[test]
    fn selected_ref_deserializes_bare_string_and_object_shorthands() {
        let bare: Vec<SelectedRef> =
            serde_json::from_value(json!(["ashlyn.body", {"id": "ashlyn.face", "role": "reference"}]))
                .unwrap();
        assert_eq!(
            bare,
            vec![
                SelectedRef { id: "ashlyn.body".into(), role: None },
                SelectedRef { id: "ashlyn.face".into(), role: Some("reference".into()) },
            ]
        );
    }

    #[test]
    fn resolve_respects_qwen4_omission_rejects_unknown_ids_and_enforces_locks() {
        let mut bundle = sample_character_bundle();
        // Qwen-4 deliberately omits `ashlyn.face` on a back-view shot.
        let body = PromptBody::Text("Rear view of <ashlyn> walking away on a beach.".into());
        let resolved = resolve_plan_references(
            &bundle,
            Some(&[SelectedRef::new("ashlyn.body")]),
            &body,
        );
        assert_eq!(resolved.selected_ids, vec!["ashlyn.body"]);
        assert_eq!(resolved.omitted_ids, vec!["ashlyn.face"]);
        assert!(resolved.unknown_ids.is_empty());

        // Qwen-4 omits ALL optional references (empty `[]`) and doesn't cite `<ashlyn>`.
        let no_ref_body = PromptBody::Text("An empty sunlit sandy beach at dusk.".into());
        let empty = resolve_plan_references(&bundle, Some(&[]), &no_ref_body);
        assert!(empty.selected_ids.is_empty());
        assert_eq!(empty.omitted_ids, vec!["ashlyn.body", "ashlyn.face"]);

        // Unknown hallucinated ID is rejected cleanly without binding.
        let bad = resolve_plan_references(
            &bundle,
            Some(&[SelectedRef::new("ashlyn.body"), SelectedRef::new("sha256:evil")]),
            &body,
        );
        assert_eq!(bad.selected_ids, vec!["ashlyn.body"]);
        assert_eq!(bad.unknown_ids, vec!["sha256:evil"]);

        // Locked edit is promoted to slot 0 even if Qwen-4 omits it; locked_include is kept.
        bundle.available_assets.push(AvailableAsset {
            id: "beach_plate".into(),
            group: None,
            kind: "image".into(),
            role: AssetRole::Edit,
            asset: "sha256:eeee".into(),
            description: None,
            mentioned: true,
            locked_edit: true,
            locked_include: true,
            slot_only: false,
            asset_type: None,
            metadata: Map::new(),
            raw_ref: None,
        });
        bundle.available_assets[1].locked_include = true;
        let locked = resolve_plan_references(
            &bundle,
            Some(&[SelectedRef::new("ashlyn.body")]),
            &body,
        );
        assert_eq!(
            locked.selected_ids,
            vec!["beach_plate", "ashlyn.body", "ashlyn.face"]
        );
        assert_eq!(locked.selected[0].1.as_deref(), Some("edit"));
    }

    #[test]
    fn expand_semantic_tags_handles_two_sheets_omitted_sheet_and_nested_json_leaves() {
        let bundle = sample_character_bundle();
        let selected_both: Vec<&AvailableAsset> = bundle.available_assets.iter().collect();
        let labels_both = HashMap::from([
            ("ashlyn.body".to_owned(), "image 1".to_owned()),
            ("ashlyn.face".to_owned(), "image 2".to_owned()),
        ]);

        // Nested JSON Ideogram leaf strings expand cleanly while JSON keys stay untouched.
        let mut json_body = PromptBody::JsonObject(
            serde_json::from_value(json!({
                "instruction_caption": {
                    "high_level_instruction": "Three clones of <ashlyn> on a beach.",
                    "content_change_instructions": [
                        { "type": "character_add", "desc": "Use <ashlyn.body> build and <ashlyn.face> likeness." }
                    ],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": []
                }
            }))
            .unwrap(),
        );
        expand_semantic_tags(&mut json_body, &bundle, &selected_both, &labels_both);
        let obj = json_body.as_json_object().unwrap();
        assert_eq!(
            obj["instruction_caption"]["high_level_instruction"],
            json!("Three clones of image 1 and image 2 on a beach.")
        );
        assert_eq!(
            obj["instruction_caption"]["content_change_instructions"][0]["desc"],
            json!("Use image 1 build and image 2 likeness.")
        );

        // When `ashlyn.face` is omitted, `<ashlyn>` expands to ONLY `"image 1"`.
        let selected_body_only = vec![&bundle.available_assets[0]];
        let labels_body_only = HashMap::from([("ashlyn.body".to_owned(), "image 1".to_owned())]);
        let mut rear_body = PromptBody::Text("Rear view of <ashlyn> walking away.".into());
        expand_semantic_tags(&mut rear_body, &bundle, &selected_body_only, &labels_body_only);
        assert_eq!(
            rear_body.as_text().unwrap(),
            "Rear view of image 1 walking away."
        );

        // When BOTH sheets are omitted, `<ashlyn>` degrades to plain text (no raw `<ashlyn>` leak).
        let mut none_body = PromptBody::Text("Portrait inspired by <ashlyn>.".into());
        expand_semantic_tags(&mut none_body, &bundle, &[], &HashMap::new());
        assert!(!none_body.as_text().unwrap().contains("<ashlyn>"));
        assert!(none_body.as_text().unwrap().contains("Ashlyn"));
    }

    /// A frame or a stretch of a video that's left out is told by its video's name, never with half of its time.
    #[test]
    fn a_frame_left_out_is_told_by_its_videos_name() {
        for name in ["Video1:7.2s", "Video1:last", "Video1:0-24"] {
            assert_eq!(omitted_fallback_phrase(name, None), "Video1");
        }
    }

    #[test]
    fn two_dot_character_look_ids_resolve_and_expand_cleanly() {
        let bundle = PromptBundle {
            human_prompt: "<ashlyn.winter> in snow".into(),
            available_assets: vec![
                AvailableAsset {
                    id: "ashlyn.winter.body".into(),
                    group: Some("ashlyn.winter".into()),
                    kind: "image".into(),
                    role: AssetRole::CharacterBody,
                    asset: "sha256:1111".into(),
                    description: Some("Winter coat turnaround".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: Some("character".into()),
                    metadata: Map::new(),
                    raw_ref: None,
                },
                AvailableAsset {
                    id: "ashlyn.winter.face".into(),
                    group: Some("ashlyn.winter".into()),
                    kind: "image".into(),
                    role: AssetRole::CharacterFace,
                    asset: "sha256:2222".into(),
                    description: None,
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: Some("character".into()),
                    metadata: Map::new(),
                    raw_ref: None,
                },
            ],
            target_model: "qwen-image-2/image".into(),
            prompt_form: PromptFormKind::Words,
            locked_params: BTreeMap::new(),
            inferable_params: vec![],
            ref_limits: None,
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            shots_before: None,
        };

        let mut body = PromptBody::Text("<ashlyn.winter> stands in snowfall.".into());
        let resolved = resolve_plan_references(
            &bundle,
            Some(&[SelectedRef::new("ashlyn.winter.body")]),
            &body,
        );
        assert_eq!(resolved.selected_ids, vec!["ashlyn.winter.body"]);
        assert_eq!(resolved.omitted_ids, vec!["ashlyn.winter.face"]);

        let labels = HashMap::from([("ashlyn.winter.body".to_owned(), "<image1>".to_owned())]);
        let selected_refs: Vec<&AvailableAsset> = resolved.selected.iter().map(|(a, _)| *a).collect();
        expand_semantic_tags(&mut body, &bundle, &selected_refs, &labels);
        assert_eq!(body.as_text().unwrap(), "<image1> stands in snowfall.");
    }

    #[test]
    fn slot_only_plate_never_shadows_selectable_user_asset_named_plate() {
        let bundle = PromptBundle {
            human_prompt: "Place the dinner <plate> on the table.".into(),
            available_assets: vec![
                AvailableAsset {
                    id: "plate".into(),
                    group: None,
                    kind: "video".into(),
                    role: AssetRole::Edit,
                    asset: "sha256:video_edit_slot".into(),
                    description: None,
                    mentioned: true,
                    locked_edit: true,
                    locked_include: true,
                    slot_only: true,
                    asset_type: None,
                    metadata: Map::new(),
                    raw_ref: None,
                },
                AvailableAsset {
                    id: "plate".into(),
                    group: None,
                    kind: "image".into(),
                    role: AssetRole::Reference,
                    asset: "sha256:ceramic_dinner_plate".into(),
                    description: Some("Blue ceramic dinner plate".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: None,
                    metadata: Map::new(),
                    raw_ref: None,
                },
                AvailableAsset {
                    id: "first_frame".into(),
                    group: None,
                    kind: "image".into(),
                    role: AssetRole::FirstFrame,
                    asset: "sha256:slot_first_frame".into(),
                    description: None,
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: true,
                    asset_type: None,
                    metadata: Map::new(),
                    raw_ref: None,
                },
            ],
            target_model: "minimax-h3/edit".into(),
            prompt_form: PromptFormKind::H3Sections,
            locked_params: BTreeMap::new(),
            inferable_params: vec![],
            ref_limits: None,
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            shots_before: None,
        };

        // `find_asset` skips `slot_only` entries and returns the selectable user asset.
        let found = bundle.find_asset("plate").expect("user plate asset found");
        assert!(!found.slot_only);
        assert_eq!(found.asset, "sha256:ceramic_dinner_plate");
        assert!(bundle.find_asset("first_frame").is_none());
        assert!(bundle.has_slot_only_asset("first_frame"));

        // Explicit selection keeps user `"plate"` and ignores purely `slot_only` `"first_frame"`
        // without flagging it as an unknown ID.
        let mut body = PromptBody::Text("Set <plate> gently on the oak table.".into());
        let resolved = resolve_plan_references(
            &bundle,
            Some(&[SelectedRef::new("plate"), SelectedRef::new("first_frame")]),
            &body,
        );
        assert_eq!(resolved.selected_ids, vec!["plate"]);
        assert_eq!(resolved.selected[0].0.asset, "sha256:ceramic_dinner_plate");
        assert!(resolved.omitted_ids.is_empty());
        assert!(resolved.unknown_ids.is_empty());

        let selected_refs: Vec<&AvailableAsset> = resolved.selected.iter().map(|(a, _)| *a).collect();
        let labels = HashMap::from([("plate".to_owned(), "<Picture 1>".to_owned())]);
        expand_semantic_tags(&mut body, &bundle, &selected_refs, &labels);
        assert_eq!(body.as_text().unwrap(), "Set <Picture 1> gently on the oak table.");

        // Implicit citation safety net also rescues the user `"plate"` when omitted from `references`.
        let cited_body = PromptBody::Text("Close-up of <plate>.".into());
        let cited = resolve_plan_references(&bundle, Some(&[]), &cited_body);
        assert_eq!(cited.selected_ids, vec!["plate"]);
        assert_eq!(cited.selected[0].0.asset, "sha256:ceramic_dinner_plate");

        // When the user `"plate"` is omitted, `expand_semantic_tags` degrades `<plate>` cleanly
        // rather than letting the `slot_only` entry overwrite it and leak `<plate>`.
        let mut omitted_body = PromptBody::Text("Serve pasta on <plate>.".into());
        expand_semantic_tags(&mut omitted_body, &bundle, &[], &HashMap::new());
        assert!(!omitted_body.as_text().unwrap().contains("<plate>"));
        assert!(omitted_body.as_text().unwrap().contains("Plate"));
    }

    #[test]
    fn missing_selected_tags_and_required_min_total_enforce_semantic_grounding() {
        let mut bundle = sample_character_bundle();
        let both: Vec<&AvailableAsset> = bundle.available_assets.iter().collect();
        // `<ashlyn>` covers both `ashlyn.body` and `ashlyn.face`.
        assert!(
            missing_selected_tags(&both, &PromptBody::Text("<ashlyn> walks by the pier.".into()))
                .is_empty()
        );
        // Citing only `<ashlyn.body>` while selecting both reports `<ashlyn.face>` missing.
        assert_eq!(
            missing_selected_tags(&both, &PromptBody::Text("Rear view of <ashlyn.body>.".into())),
            vec!["<ashlyn.face>"]
        );

        // Required minimum reference check rejects empty selection when selectable assets exist.
        bundle.ref_limits = Some(RefLimits {
            min_total: Some(1),
            max_images: Some(9),
            max_videos: Some(3),
            max_audios: Some(3),
            max_total: Some(12),
        });
        let empty = resolve_plan_references(
            &bundle,
            Some(&[]),
            &PromptBody::Text("Empty street.".into()),
        );
        assert!(
            empty
                .exceeded_limits
                .as_deref()
                .is_some_and(|e| e.contains("below required minimum of 1")),
            "expected min_total violation, got: {:?}",
            empty.exceeded_limits
        );

        // Sole selectable reference gets locked when min_total >= 1.
        bundle.available_assets.truncate(1);
        assert!(!bundle.available_assets[0].locked_include);
        bundle.lock_required_single_reference();
        assert!(bundle.available_assets[0].locked_include);
    }
}
