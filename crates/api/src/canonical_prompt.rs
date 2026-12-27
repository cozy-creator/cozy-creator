//! Project-agnostic canonical prompt JSON, enhancer selector (`qwen4`, `official`, `off`, or a
//! custom `<org>/<pkg>/<fn>` enhancer package), guide resolution, and cache keying (`cl-1454`,
//! `cl-1496`).
//!
//! Layer 1 (Calcifer) compiles Cozy canvas syntax (`<Edit:Photo> with <Ref1>`) into
//! [`CanonicalPrompt`]. Layer 2 dispatches enhancement to the configured weightless composable
//! package (default [`DEFAULT_ENHANCER_TARGET`] = `"_/prompt-enhancer/enhance"`, or any compatible
//! `.wasm` drop-in package), which owns 1024 px reference-image capping, `PROMPT_GUIDE.md`
//! formatting, `_/qwen4/ask` / official upsampler invocation, and strict output validation.

pub use cozy_model_catalog::models::minimax_h3::subjects as six_section;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use crate::{builtins, interface::Interface};

/// Default built-in weightless composable prompt-enhancer target (`cl-1496`).
pub const DEFAULT_ENHANCER_TARGET: &str = "_/prompt-enhancer/enhance";

/// Global, per-box, or per-run prompt enhancement selector (`calcifer.prompt_enhancer`,
/// `--rewriter`).
///
/// Accepts the built-in shorthands (`"qwen4"`, `"official"`, `"off"`) OR any compatible package
/// target reference (`"<org>/<pkg>/<fn>[@release]"` / `"<pkg>/<fn>[@release]"`) so third-party
/// `.wasm` prompt enhancers drop in seamlessly.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum EnhancerMode {
    /// Default: invoke `_/prompt-enhancer/enhance` in Qwen-4 mode.
    #[default]
    Qwen4,
    /// Invoke `_/prompt-enhancer/enhance` in the target model's declared official upsampler mode.
    Official,
    /// Invoke a custom drop-in enhancer package target (`"<org>/<pkg>/<fn>[@release]"`).
    Custom(String),
    /// Skip prompt enhancement and render the raw compiled prompt directly.
    Off,
}

/// Validates a custom prompt-enhancer package target (`<org>/<pkg>/<fn>[@rel]`).
///
/// Requires all 3 segments so 2-segment Hub checkpoint/model refs (e.g. `qwen/qwen3.5-9b`,
/// `acme/rewriter`) are refused rather than misparsed as package targets (`cl-1475`, `cl-1496`).
fn is_valid_custom_target(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 || trimmed.contains("..") {
        return false;
    }
    let (base, release) = match trimmed.split_once('@') {
        Some((b, r)) => (b, Some(r)),
        None => (trimmed, None),
    };
    if let Some(rel) = release
        && (rel.is_empty()
            || !rel
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+' | b'_')))
    {
        return false;
    }
    let parts: Vec<&str> = base.split('/').collect();
    if parts.len() != 3 {
        return false;
    }
    parts.iter().all(|seg| {
        !seg.is_empty()
            && !seg.bytes().all(|b| b == b'.')
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    })
}

impl EnhancerMode {
    /// Canonical config/API string representation (`"qwen4"`, `"official"`, `"off"`, or custom target).
    pub fn as_str(&self) -> &str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::Official => "official",
            Self::Custom(target) => target.as_str(),
            Self::Off => "off",
        }
    }

    /// Human-readable label shown in UI/notes.
    pub fn label(&self) -> &str {
        match self {
            Self::Qwen4 => "Qwen-4",
            Self::Official => "Official",
            Self::Custom(target) => target.as_str(),
            Self::Off => "Off",
        }
    }

    /// Resolved Cozy package target invoked by Calcifer (`None` when [`Self::Off`]).
    pub fn target(&self) -> Option<&str> {
        match self {
            Self::Qwen4 | Self::Official => Some(DEFAULT_ENHANCER_TARGET),
            Self::Custom(target) => Some(target.as_str()),
            Self::Off => None,
        }
    }

    /// Mode field passed into the prompt-enhancer package (`"qwen4"` or `"official"`).
    pub const fn package_mode(&self) -> Option<&'static str> {
        match self {
            Self::Qwen4 | Self::Custom(_) => Some("qwen4"),
            Self::Official => Some("official"),
            Self::Off => None,
        }
    }

    /// Strict parser for config / Settings values (`qwen4`, `official`, `off`, or `<org>/<pkg>/<fn>`).
    pub fn parse_strict(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "qwen4" | "qwen-4" | "_/prompt-enhancer/enhance" | "prompt-enhancer/enhance" => {
                Some(Self::Qwen4)
            }
            "official" => Some(Self::Official),
            "off" => Some(Self::Off),
            _ if is_valid_custom_target(trimmed) => Some(Self::Custom(trimmed.to_owned())),
            _ => None,
        }
    }

    /// Permissive parser accepting legacy/CLI aliases (`auto`/`default` -> `Qwen4`,
    /// `native` -> `Official`, `raw`/`none` -> `Off`, plus `<org>/<pkg>/<fn>` custom targets).
    pub fn parse_lenient(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "qwen4"
            | "qwen-4"
            | "auto"
            | "default"
            | "_/prompt-enhancer/enhance"
            | "prompt-enhancer/enhance" => Some(Self::Qwen4),
            "official" | "native" => Some(Self::Official),
            "off" | "raw" | "none" => Some(Self::Off),
            _ if is_valid_custom_target(trimmed) => Some(Self::Custom(trimmed.to_owned())),
            _ => None,
        }
    }
}

impl fmt::Display for EnhancerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for EnhancerMode {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for EnhancerMode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse_strict(&raw).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "expected \"qwen4\", \"official\", \"off\", or a package target \"<org>/<pkg>/<fn>\" (got {raw:?})"
            ))
        })
    }
}

/// One ordered, 1-indexed media attachment in a [`CanonicalPrompt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalMedia {
    /// 1-indexed media slot; when an edit target is present, it is promoted to `slot == 1`.
    pub slot: usize,
    /// `"edit"`, `"reference"`, `"first_frame"`, `"last_frame"`, `"audio"`, or `"video"`.
    pub role: String,
    /// `"image"`, `"video"`, or `"audio"`.
    pub kind: String,
    /// Target model's declared reference label (e.g. `"<Picture 1>"`, `"<image1>"`, `"image 1"`).
    pub label: String,
    /// Content-addressed digest (`sha256:<hex>`) or caller-supplied asset handle.
    pub asset: String,
    /// Optional cached visual description for richer grounding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional grouping key linking reference pictures that belong to the same expandable
    /// `<Character>` reference (`xs-294`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_group: Option<String>,
    /// Optional sheet kind within a character reference group (`"face"` or `"body"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet_kind: Option<String>,
    /// Whether this slot is pinned by the user (`role == "edit"`, explicit `<Face:Char>` /
    /// `<Body:Char>`, standalone references, `first_frame`/`last_frame`) and MUST NOT be dropped
    /// by dynamic reference selection (`xs-294`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
}

impl CanonicalMedia {
    /// Returns `true` when this media slot is mandatory and MUST NOT be dropped by dynamic
    /// reference selection:
    /// - `role == "edit"` (base image or video plate being edited),
    /// - explicitly marked `pinned == true` (e.g. user-pinned `<Face:Char>` / `<Body:Char>`,
    ///   standalone references, `first_frame`/`last_frame`), or
    /// - not belonging to a named `character_group` (any standalone media attachment).
    pub fn is_pinned(&self) -> bool {
        self.pinned
            || self.role.eq_ignore_ascii_case("edit")
            || self
                .character_group
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
    }
}

/// Project-agnostic canonical prompt payload passed into Layer 2 enhancement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanonicalPrompt {
    /// Prompt text with Cozy mentions compiled into the target model's native reference labels.
    pub prompt: String,
    /// Ordered 1-indexed media attachments (`slot == 1..=N`, edit promoted to slot 1).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<CanonicalMedia>,
    /// Selected operation on a video plate, when the caller supplies one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_mode: Option<String>,
    /// Optional negative prompt authored by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Optional target aspect ratio (e.g. `"16:9"`, `"1:1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    /// Optional target clip duration in seconds (e.g. `5.0`, `10.0`, `15.0`) for video models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f64>,
    /// Optional target audio-synthesis flag (`true` = synthesize new audio, `false` = no synthesized audio).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generate_audio: Option<bool>,
    /// Optional source-audio conditioning flag (`true` = condition on source video or `<Audio N>` audio).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hear_source_audio: Option<bool>,
    /// Optional description of outward `edit_frame` canvas expansion (outpaint margins and
    /// interior preservation policy) when `edit_frame.has_outpaint()` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canvas_expansion: Option<String>,
}

impl CanonicalPrompt {
    /// Memoize the complete canonical request together with its model, enhancer and guide.
    pub fn cache_key(
        &self,
        model_target: &str,
        mode: &EnhancerMode,
        guide_sha256: &str,
    ) -> String {
        // Normalize `duration_s` to match `build_enhancer_input`: non-finite or non-positive
        // values are treated as omitted (`None`), and finite positive floats keep canonical bits.
        let mut normalized = self.clone();
        normalized.duration_s = normalized
            .duration_s
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| f64::from_bits(d.to_bits()));
        // The rewriter sees the full request, including roles and descriptions.
        let envelope = json!({
            "v": 2,
            "model_target": model_target.trim(),
            "mode": mode.as_str(),
            "request": &normalized,
            "guide_sha256": guide_sha256,
        });
        sha256_hex(envelope.to_string().as_bytes())
    }

    /// Whether slot 1 is an in-place edit target (`role == "edit"`).
    pub fn is_edit(&self) -> bool {
        self.media.iter().any(|m| m.role.eq_ignore_ascii_case("edit"))
    }
}

/// SHA-256 lowercase hex digest of `guide` (used for memoization invalidation when a model guide
/// or TensorHub override changes).
pub fn guide_sha256(guide: &str) -> String {
    sha256_hex(guide.as_bytes())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Returns `true` when `haystack` preserves a model media reference `label`:
/// - Bracketed labels (`<Picture 1>`, `<image2>`, `<image_1>`) use exact substring matching.
/// - Plain labels (`image 1`) use ASCII word-boundary case-insensitive matching (so `"image 1"`
///   never falsely matches `"image 10"`) and also accept natural English ordinal aliases
///   (`"first image"` .. `"tenth image"`, as emitted by FLUX.3 Klein's official upsampler).
pub fn contains_media_label(haystack: &str, label: &str) -> bool {
    let label = label.trim();
    if label.is_empty() {
        return false;
    }
    if label.starts_with('<') && label.ends_with('>') {
        return haystack.contains(label);
    }
    if contains_word_ci(haystack, label) {
        return true;
    }
    ordinal_image_alias(label).is_some_and(|alias| contains_word_ci(haystack, alias))
}

fn contains_word_ci(haystack: &str, needle: &str) -> bool {
    let hay_bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();
    if needle_bytes.is_empty() || needle_bytes.len() > hay_bytes.len() {
        return false;
    }
    for start in 0..=hay_bytes.len() - needle_bytes.len() {
        let end = start + needle_bytes.len();
        if !hay_bytes[start..end].eq_ignore_ascii_case(needle_bytes) {
            continue;
        }
        let left_ok = start == 0 || !hay_bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hay_bytes.len() || !hay_bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn ordinal_image_alias(label: &str) -> Option<&'static str> {
    let mut parts = label.split_ascii_whitespace();
    let prefix = parts.next()?;
    let num = parts.next()?;
    if parts.next().is_some() || !prefix.eq_ignore_ascii_case("image") {
        return None;
    }
    match num {
        "1" => Some("first image"),
        "2" => Some("second image"),
        "3" => Some("third image"),
        "4" => Some("fourth image"),
        "5" => Some("fifth image"),
        "6" => Some("sixth image"),
        "7" => Some("seventh image"),
        "8" => Some("eighth image"),
        "9" => Some("ninth image"),
        "10" => Some("tenth image"),
        _ => None,
    }
}

/// Returns `true` when `media` has at least one expandable character reference group with `>= 2`
/// sheets and at least one unpinned slot so Qwen-4 has a real reference-selection choice (`xs-294`).
pub fn has_selectable_media(media: &[CanonicalMedia]) -> bool {
    let mut group_counts: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for m in media {
        if let Some(group) = m
            .character_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let entry = group_counts.entry(group).or_default();
            entry.0 += 1;
            if !m.is_pinned() {
                entry.1 += 1;
            }
        }
    }
    group_counts
        .values()
        .any(|&(total, unpinned)| total >= 2 && unpinned >= 1)
}

/// Parse a raw JSON `selected_slots` array (`[1, 2, 4]`) into positive 1-indexed slot numbers.
/// Returns `None` if absent, null, not an array, empty, or containing any non-positive-integer
/// item so callers fail closed cleanly.
pub fn parse_raw_selected_slots(raw: Option<&Value>) -> Option<Vec<usize>> {
    let arr = raw?.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut slots = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_u64()?;
        if n == 0 {
            return None;
        }
        slots.push(usize::try_from(n).ok()?);
    }
    Some(slots)
}

/// Fail-closed validation of requested `selected_slots` against `media` (`xs-294`).
///
/// Guarantees:
/// - Returns `None` if `media` or `requested` is empty, OR if ANY requested index is out of range
///   (not matching any `media[].slot`), signaling callers to fall back to keeping all slots.
/// - NEVER drops any slot with `role == "edit"` or `is_pinned() == true` (standalone refs,
///   user-pinned `<Face:Char>` / `<Body:Char>`, `first_frame`/`last_frame`, audio/video).
/// - NEVER drops ALL sheets of any mentioned `character_group` (restores all sheets of that group
///   if none survived).
/// - Deduplicates and returns kept slots strictly in `media`'s original ascending order.
pub fn validate_selected_slots(
    media: &[CanonicalMedia],
    requested: &[usize],
) -> Option<Vec<usize>> {
    if media.is_empty() || requested.is_empty() {
        return None;
    }
    let valid_slots: BTreeSet<usize> = media.iter().map(|m| m.slot).collect();
    if requested.iter().any(|slot| !valid_slots.contains(slot)) {
        return None;
    }

    let mut kept: BTreeSet<usize> = requested.iter().copied().collect();

    // Guard 1 & 2: never drop edit targets or pinned/standalone references.
    for m in media {
        if m.is_pinned() {
            kept.insert(m.slot);
        }
    }

    // Guard 3: never drop ALL sheets of any mentioned character reference group.
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for m in media {
        if let Some(group) = m
            .character_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            groups.entry(group).or_default().push(m.slot);
        }
    }
    for group_slots in groups.values() {
        if !group_slots.iter().any(|slot| kept.contains(slot)) {
            kept.extend(group_slots.iter().copied());
        }
    }

    let ordered: Vec<usize> = media
        .iter()
        .filter(|m| kept.contains(&m.slot))
        .map(|m| m.slot)
        .collect();
    Some(ordered)
}

/// If `label` is a positional numbered image reference label, rewrites its number to `new_pos`
/// (1-indexed for `<Picture N>`, `<imageN>`, `<image_N>`, `image N`; 0-indexed for
/// `<ref_image_I>`). Returns `None` for non-positional labels (e.g. `<Sophia>`, `<Audio 1>`).
pub fn renumber_positional_label(label: &str, new_pos: usize) -> Option<String> {
    let trimmed = label.trim();
    if let Some(inner) = trimmed.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
        if let Some(n) = inner.strip_prefix("Picture ")
            && !n.is_empty()
            && n.bytes().all(|b| b.is_ascii_digit())
        {
            return Some(format!("<Picture {new_pos}>"));
        }
        if let Some(n) = inner.strip_prefix("image_")
            && !n.is_empty()
            && n.bytes().all(|b| b.is_ascii_digit())
        {
            return Some(format!("<image_{new_pos}>"));
        }
        if let Some(n) = inner.strip_prefix("image")
            && !n.is_empty()
            && n.bytes().all(|b| b.is_ascii_digit())
        {
            return Some(format!("<image{new_pos}>"));
        }
        if let Some(i) = inner.strip_prefix("ref_image_")
            && !i.is_empty()
            && i.bytes().all(|b| b.is_ascii_digit())
        {
            return Some(format!("<ref_image_{}>", new_pos.saturating_sub(1)));
        }
        return None;
    }
    let mut parts = trimmed.split_ascii_whitespace();
    let prefix = parts.next()?;
    let num = parts.next()?;
    if parts.next().is_none()
        && prefix.eq_ignore_ascii_case("image")
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return Some(format!("{prefix} {new_pos}"));
    }
    None
}

fn match_leading_ascii_case(matched: &str, replacement: &str) -> String {
    let first_upper = matched
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_uppercase);
    if !first_upper {
        return replacement.to_owned();
    }
    let mut chars = replacement.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {
            let mut out = String::with_capacity(replacement.len());
            out.push(c.to_ascii_uppercase());
            out.push_str(chars.as_str());
            out
        }
        _ => replacement.to_owned(),
    }
}

/// Atomically rewrites media labels in `text` according to `remaps` (`(old_label, new_label)`) in
/// a single collision-free pass (longest pattern first, word-boundary-safe for plain `image N` and
/// its natural English ordinal aliases `"first image"`..`"tenth image"`).
pub fn rewrite_media_labels_atomically(text: &str, remaps: &[(String, String)]) -> String {
    if remaps.is_empty() || text.is_empty() {
        return text.to_owned();
    }

    struct Rule {
        old: String,
        new: String,
        bracketed: bool,
    }

    let mut rules: Vec<Rule> = Vec::with_capacity(remaps.len() * 2);
    for (old_raw, new_raw) in remaps {
        let old = old_raw.trim();
        let new = new_raw.trim();
        if old.is_empty() || new.is_empty() || old == new {
            continue;
        }
        let bracketed = old.starts_with('<') && old.ends_with('>');
        rules.push(Rule {
            old: old.to_owned(),
            new: new.to_owned(),
            bracketed,
        });
        if !bracketed
            && let (Some(old_ord), Some(new_ord)) =
                (ordinal_image_alias(old), ordinal_image_alias(new))
            && old_ord != new_ord
        {
            rules.push(Rule {
                old: old_ord.to_owned(),
                new: new_ord.to_owned(),
                bracketed: false,
            });
        }
    }
    if rules.is_empty() {
        return text.to_owned();
    }
    // Longest patterns first so `"image 10"` always matches before `"image 1"`.
    rules.sort_by(|a, b| b.old.len().cmp(&a.old.len()));

    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    while pos < bytes.len() {
        let mut matched_rule: Option<(&Rule, usize)> = None;
        for rule in &rules {
            let end = pos + rule.old.len();
            if end > bytes.len() {
                continue;
            }
            if rule.bracketed {
                if &bytes[pos..end] == rule.old.as_bytes() {
                    matched_rule = Some((rule, end));
                    break;
                }
            } else if bytes[pos..end].eq_ignore_ascii_case(rule.old.as_bytes()) {
                let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
                let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
                if left_ok && right_ok {
                    matched_rule = Some((rule, end));
                    break;
                }
            }
        }
        if let Some((rule, end)) = matched_rule {
            if rule.bracketed {
                out.push_str(&rule.new);
            } else {
                out.push_str(&match_leading_ascii_case(&text[pos..end], &rule.new));
            }
            pos = end;
        } else {
            let ch = text[pos..].chars().next().expect("valid UTF-8 boundary");
            out.push(ch);
            pos += ch.len_utf8();
        }
    }
    out
}

/// Deterministic result of applying dynamic reference-image selection and atomic label renumbering
/// (`xs-294`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaSelectionOutcome {
    /// Rewritten prompt with all kept positional labels atomically renumbered.
    pub prompt: String,
    /// Filtered `CanonicalMedia` entries in canonical order with updated `slot` and `label`.
    pub kept_media: Vec<CanonicalMedia>,
    /// Original pre-renumbering `label` for each entry in `kept_media` (parallel index).
    pub original_labels: Vec<String>,
    /// Original labels of dropped slots that were still cited in `prompt_text` before renumbering.
    /// Non-empty means the enhancer contradicted `selected_slots` (or prematurely renumbered labels),
    /// allowing strict validators to fail closed via `ValidationError::DanglingMediaLabel`.
    pub cited_dropped_labels: Vec<String>,
    /// Original 1-indexed `CanonicalMedia.slot` numbers that survived selection (`None` when
    /// dynamic selection was inactive or failed closed because `raw_requested` was omitted/invalid).
    pub selected_slots: Option<Vec<usize>>,
}

/// Applies fail-closed dynamic reference selection and atomic label renumbering to `prompt_text`
/// (`xs-294`):
/// 1. Validates `raw_requested` against `canonical.media` (falling back cleanly to all slots if
///    dynamic selection is inactive, `raw_requested` is `None`, or any slot is out of range).
/// 2. Records any dropped slot's original label that still appears in `prompt_text` (after
///    stripping `<think>` blocks) in `cited_dropped_labels` instead of silently restoring it, so
///    downstream validation rejects dangling or prematurely-renumbered citations loudly.
/// 3. Renumbers kept prompt-attached image labels atomically across both `kept_media` and `prompt`.
pub fn apply_selected_slots_and_renumber(
    canonical: &CanonicalPrompt,
    prompt_text: &str,
    raw_requested: Option<&[usize]>,
) -> MediaSelectionOutcome {
    let unchanged = || MediaSelectionOutcome {
        prompt: prompt_text.to_owned(),
        kept_media: canonical.media.clone(),
        original_labels: canonical.media.iter().map(|m| m.label.clone()).collect(),
        cited_dropped_labels: Vec::new(),
        selected_slots: None,
    };

    if !has_selectable_media(&canonical.media) {
        return unchanged();
    }
    let Some(requested) = raw_requested else {
        return unchanged();
    };
    let Some(validated) = validate_selected_slots(&canonical.media, requested) else {
        return unchanged();
    };

    let kept_set: BTreeSet<usize> = validated.into_iter().collect();
    let cleaned_for_check = crate::think::strip_think_blocks(prompt_text);

    // Record any dropped slot's original label still cited in the rewritten prose so strict
    // validation rejects dangling references and premature manual renumbering loudly.
    let mut cited_dropped_labels = Vec::new();
    for m in &canonical.media {
        let label = m.label.trim();
        if !kept_set.contains(&m.slot)
            && !label.is_empty()
            && contains_media_label(&cleaned_for_check, label)
        {
            cited_dropped_labels.push(label.to_owned());
        }
    }

    let mut kept_media = Vec::with_capacity(kept_set.len());
    let mut original_labels = Vec::with_capacity(kept_set.len());
    let mut selected_slots = Vec::with_capacity(kept_set.len());
    let mut remaps: Vec<(String, String)> = Vec::new();
    let mut img_pos: usize = 0;

    for m in &canonical.media {
        if !kept_set.contains(&m.slot) {
            continue;
        }
        selected_slots.push(m.slot);
        original_labels.push(m.label.clone());
        let mut updated = m.clone();
        updated.slot = kept_media.len() + 1;
        if m.kind.eq_ignore_ascii_case("image") && !m.label.trim().is_empty() {
            img_pos += 1;
            if let Some(new_label) = renumber_positional_label(&m.label, img_pos)
                && new_label != m.label
            {
                remaps.push((m.label.clone(), new_label.clone()));
                updated.label = new_label;
            }
        }
        kept_media.push(updated);
    }

    let renumbered_prompt = rewrite_media_labels_atomically(prompt_text, &remaps);
    MediaSelectionOutcome {
        prompt: renumbered_prompt,
        kept_media,
        original_labels,
        cited_dropped_labels,
        selected_slots: Some(selected_slots),
    }
}

/// Resolve the effective Markdown prompting style guide for `package`:
/// 1. TensorHub / loaded release `cozy.package/1` manifest `prompt_guide` override (if non-empty),
/// 2. Built-in `ModelSpec.prompt_guide` (`PROMPT_GUIDE.md`),
/// 3. Fallback to `interface.prompting` `rules` when no `PROMPT_GUIDE.md` exists (e.g. third-party `.wasm` packages).
pub fn resolve_prompt_guide(package: &str, interface: Option<&Interface>) -> Option<String> {
    if let Some(guide) = interface
        .and_then(|iface| iface.prompt_guide.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(guide.to_owned());
    }
    if let Some(builtin) = builtins::find(package)
        && let Some(guide) = builtin
            .spec
            .prompt_guide
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        return Some(guide.to_owned());
    }
    let iface = interface?;
    let profile = iface
        .prompting
        .values()
        .find_map(|dialects| dialects.get("default").or_else(|| dialects.values().next()))?;
    let rules = profile.rules.trim();
    (!rules.is_empty()).then(|| rules.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_edit_prompt() -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: "Edit <Picture 1> swap person-1 with <Picture 2> and person-2 with <Picture 3>"
                .into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "<Picture 1>".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        }
    }

    #[test]
    fn enhancer_mode_parses_builtins_and_custom_package_targets() {
        assert_eq!(EnhancerMode::parse_strict("qwen4"), Some(EnhancerMode::Qwen4));
        assert_eq!(
            EnhancerMode::parse_strict("_/prompt-enhancer/enhance"),
            Some(EnhancerMode::Qwen4)
        );
        assert_eq!(
            EnhancerMode::parse_strict("prompt-enhancer/enhance"),
            Some(EnhancerMode::Qwen4)
        );
        assert_eq!(EnhancerMode::parse_strict("official"), Some(EnhancerMode::Official));
        assert_eq!(EnhancerMode::parse_strict("off"), Some(EnhancerMode::Off));
        assert_eq!(
            EnhancerMode::parse_strict("acme/my-enhancer/enhance"),
            Some(EnhancerMode::Custom("acme/my-enhancer/enhance".into()))
        );
        assert_eq!(
            EnhancerMode::parse_strict("acme/my-enhancer/enhance@0.2.0"),
            Some(EnhancerMode::Custom("acme/my-enhancer/enhance@0.2.0".into()))
        );
        assert_eq!(EnhancerMode::parse_strict("bogus"), None);
        assert_eq!(EnhancerMode::parse_strict("../evil/enhance"), None);
        assert_eq!(EnhancerMode::parse_strict("././."), None);
        assert_eq!(EnhancerMode::parse_strict("acme/./enhance"), None);
        assert_eq!(EnhancerMode::parse_strict("acme/.../enhance"), None);
        assert_eq!(EnhancerMode::parse_strict("a/b/c/d"), None);
        // 2-segment Hub checkpoint/model refs must be refused (cl-1475).
        assert_eq!(EnhancerMode::parse_strict("qwen/qwen3.5-9b"), None);
        assert_eq!(EnhancerMode::parse_strict("acme/rewriter"), None);
        assert_eq!(EnhancerMode::parse_lenient("qwen/qwen3.5-9b"), None);
        assert_eq!(EnhancerMode::parse_lenient("acme/rewriter"), None);

        assert_eq!(EnhancerMode::Qwen4.target(), Some(DEFAULT_ENHANCER_TARGET));
        assert_eq!(EnhancerMode::Official.target(), Some(DEFAULT_ENHANCER_TARGET));
        assert_eq!(
            EnhancerMode::Custom("acme/my-enhancer/enhance".into()).target(),
            Some("acme/my-enhancer/enhance")
        );
        assert_eq!(EnhancerMode::Off.target(), None);

        assert_eq!(EnhancerMode::parse_lenient("native"), Some(EnhancerMode::Official));
        assert_eq!(EnhancerMode::parse_lenient("auto"), Some(EnhancerMode::Qwen4));
        assert_eq!(EnhancerMode::parse_lenient("raw"), Some(EnhancerMode::Off));
    }

    #[test]
    fn cache_key_hits_on_identical_inputs_and_invalidates_on_any_change() {
        let base = sample_edit_prompt();
        let guide_a = guide_sha256("# Guide A");
        let guide_b = guide_sha256("# Guide B");

        let k0 = base.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, &guide_a);
        let k0_repeat =
            base.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, &guide_a);
        assert_eq!(k0, k0_repeat);

        let mut diff_prompt = base.clone();
        diff_prompt.prompt.push_str(" at dusk");
        assert_ne!(
            k0,
            diff_prompt.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, &guide_a)
        );

        let mut diff_media = base.clone();
        diff_media.media[1].asset = "sha256:9999".into();
        assert_ne!(
            k0,
            diff_media.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, &guide_a)
        );

        assert_ne!(
            k0,
            base.cache_key("p-h3-image/generate", &EnhancerMode::Qwen4, &guide_a)
        );

        assert_ne!(
            k0,
            base.cache_key("minimax-h3-image/generate", &EnhancerMode::Official, &guide_a)
        );

        assert_ne!(
            k0,
            base.cache_key(
                "minimax-h3-image/generate",
                &EnhancerMode::Custom("acme/custom-pe/enhance".into()),
                &guide_a
            )
        );

        assert_ne!(
            k0,
            base.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, &guide_b)
        );

        // Video duration and audio flags invalidate the cache key cleanly (`cr-675`).
        let mut dur_5 = base.clone();
        dur_5.duration_s = Some(5.0);
        let k_dur_5 = dur_5.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, &guide_a);

        let mut dur_15 = dur_5.clone();
        dur_15.duration_s = Some(15.0);
        let k_dur_15 = dur_15.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, &guide_a);
        assert_ne!(k_dur_5, k_dur_15);

        let mut gen_audio_on = dur_15.clone();
        gen_audio_on.generate_audio = Some(true);
        let mut gen_audio_off = dur_15.clone();
        gen_audio_off.generate_audio = Some(false);
        assert_ne!(
            gen_audio_on.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, &guide_a),
            gen_audio_off.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, &guide_a)
        );

        let mut hear_on = gen_audio_off.clone();
        hear_on.hear_source_audio = Some(true);
        let mut hear_off = gen_audio_off.clone();
        hear_off.hear_source_audio = Some(false);
        assert_ne!(
            hear_on.cache_key("minimax-h3/edit", &EnhancerMode::Qwen4, &guide_a),
            hear_off.cache_key("minimax-h3/edit", &EnhancerMode::Qwen4, &guide_a)
        );

        // Non-finite or non-positive `duration_s` normalizes identically to `None` in `cache_key`.
        let k_none = base.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, &guide_a);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -5.0] {
            let mut invalid_dur = base.clone();
            invalid_dur.duration_s = Some(invalid);
            assert_eq!(
                invalid_dur.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, &guide_a),
                k_none,
                "invalid duration_s {invalid:?} must normalize to None in cache_key"
            );
        }

        let mut with_expansion = base.clone();
        with_expansion.canvas_expansion =
            Some("expanded outward (left +25%, right +25%; interior freely editable)".into());
        assert_ne!(
            k0,
            with_expansion.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, &guide_a)
        );
    }

    #[test]
    fn resolve_prompt_guide_prefers_tensorhub_override_over_builtin() {
        let builtin_guide = resolve_prompt_guide("minimax-h3-image", None)
            .expect("minimax-h3-image ships PROMPT_GUIDE_IMAGE.md");
        assert!(builtin_guide.contains("<Picture 1>"));
        assert!(builtin_guide.contains("<Subject 1>"));

        let mut override_iface = Interface::default();
        override_iface.prompt_guide = Some("# TensorHub Override Guide".into());
        assert_eq!(
            resolve_prompt_guide("minimax-h3-image", Some(&override_iface)).as_deref(),
            Some("# TensorHub Override Guide")
        );
    }

    fn expandable_character_prompt(label_fmt: &str) -> CanonicalPrompt {
        let mk = |n: usize| match label_fmt {
            "picture" => format!("<Picture {n}>"),
            "qwen" => format!("<image{n}>"),
            "klein" => format!("image {n}"),
            "ref_i" => format!("<ref_image_{}>", n - 1),
            other => panic!("unknown label_fmt {other}"),
        };
        CanonicalPrompt {
            prompt: format!(
                "Edit {} headshot of {} {} beside {} {}",
                mk(1),
                mk(2),
                mk(3),
                mk(4),
                mk(5)
            ),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: mk(1),
                    asset: "sha256:edit".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: mk(2),
                    asset: "sha256:alice_face".into(),
                    description: Some("Alice face".into()),
                    character_group: Some("alice:default".into()),
                    sheet_kind: Some("face".into()),
                    pinned: false,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: mk(3),
                    asset: "sha256:alice_body".into(),
                    description: None,
                    character_group: Some("alice:default".into()),
                    sheet_kind: Some("body".into()),
                    pinned: false,
                },
                CanonicalMedia {
                    slot: 4,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: mk(4),
                    asset: "sha256:bob_face".into(),
                    description: Some("Bob face".into()),
                    character_group: Some("bob:default".into()),
                    sheet_kind: Some("face".into()),
                    pinned: false,
                },
                CanonicalMedia {
                    slot: 5,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: mk(5),
                    asset: "sha256:bob_body".into(),
                    description: None,
                    character_group: Some("bob:default".into()),
                    sheet_kind: Some("body".into()),
                    pinned: false,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        }
    }

    #[test]
    fn dynamic_selection_renumbers_middle_drops_atomically_across_all_label_dialects() {
        // 1. `<Picture N>` headshot drops Alice body (slot 3), renumbers Bob (4->3, 5->4).
        let pic = expandable_character_prompt("picture");
        assert!(has_selectable_media(&pic.media));
        let out = apply_selected_slots_and_renumber(
            &pic,
            "<Picture 1> is edited. <Picture 2> is <Subject 1>. <Picture 4> and <Picture 5> are <Subject 2>.",
            Some(&[1, 2, 4, 5]),
        );
        assert_eq!(out.selected_slots, Some(vec![1, 2, 4, 5]));
        assert_eq!(
            out.prompt,
            "<Picture 1> is edited. <Picture 2> is <Subject 1>. <Picture 3> and <Picture 4> are <Subject 2>."
        );
        assert!(!out.prompt.contains("<Picture 5>"));
        assert_eq!(
            out.kept_media
                .iter()
                .map(|m| (m.slot, m.label.as_str(), m.asset.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (1, "<Picture 1>", "sha256:edit"),
                (2, "<Picture 2>", "sha256:alice_face"),
                (3, "<Picture 3>", "sha256:bob_face"),
                (4, "<Picture 4>", "sha256:bob_body"),
            ]
        );

        // 2. `<imageN>` body-only drops Alice face (slot 2) and Bob body (slot 5), renumbers 3->2 and 4->3.
        let qwen = expandable_character_prompt("qwen");
        let qwen_out = apply_selected_slots_and_renumber(
            &qwen,
            "Edit <image1> with the silhouette from <image3> and the face from <image4>.",
            Some(&[1, 3, 4]),
        );
        assert_eq!(qwen_out.selected_slots, Some(vec![1, 3, 4]));
        assert_eq!(
            qwen_out.prompt,
            "Edit <image1> with the silhouette from <image2> and the face from <image3>."
        );
        assert!(!qwen_out.prompt.contains("<image4>"));

        // 3. `image N` + natural English ordinals + word-boundary safety (`image 10` never collides with `image 1`).
        let klein = expandable_character_prompt("klein");
        let klein_out = apply_selected_slots_and_renumber(
            &klein,
            "Edit image 1 using image 2, Fourth image, and Image 5 (ignore image 10).",
            Some(&[1, 2, 4, 5]),
        );
        assert_eq!(
            klein_out.prompt,
            "Edit image 1 using image 2, Third image, and Image 4 (ignore image 10)."
        );

        // 4. 0-indexed `<ref_image_i>` renumbers cleanly without chaining collisions.
        let ref_i = expandable_character_prompt("ref_i");
        let ref_out = apply_selected_slots_and_renumber(
            &ref_i,
            "Edit <ref_image_0> using <ref_image_1>, <ref_image_3>, and <ref_image_4>.",
            Some(&[1, 2, 4, 5]),
        );
        assert_eq!(
            ref_out.prompt,
            "Edit <ref_image_0> using <ref_image_1>, <ref_image_2>, and <ref_image_3>."
        );
    }

    #[test]
    fn dynamic_selection_fail_closed_guards_and_video_plate_offset() {
        let mut prompt = expandable_character_prompt("picture");
        // Mark slot 4 as pinned `<Face:Bob>` (single sheet by removing slot 5).
        prompt.media.pop();
        prompt.media[3].pinned = true;

        // Guard 1: refuses to drop `role: "edit"` (slot 1) -> restored.
        assert_eq!(
            validate_selected_slots(&prompt.media, &[2, 4]),
            Some(vec![1, 2, 4])
        );
        // Guard 2: refuses to drop pinned slot 4 -> restored.
        assert_eq!(
            validate_selected_slots(&prompt.media, &[1, 2]),
            Some(vec![1, 2, 4])
        );
        // Guard 3: refuses to drop ALL sheets of Alice (2 & 3) -> restores both 2 & 3.
        assert_eq!(
            validate_selected_slots(&prompt.media, &[1, 4]),
            Some(vec![1, 2, 3, 4])
        );
        // Guard 4: out-of-range or empty returns None (caller falls back to all slots).
        assert_eq!(validate_selected_slots(&prompt.media, &[1, 2, 99]), None);
        assert_eq!(validate_selected_slots(&prompt.media, &[]), None);
        assert_eq!(parse_raw_selected_slots(Some(&json!([0, 1]))), None);
        assert_eq!(parse_raw_selected_slots(Some(&json!(["1"]))), None);
        assert_eq!(parse_raw_selected_slots(None), None);

        // Guard 5: if rewritten prompt still cites dropped `<Picture 3>`, record it in
        // `cited_dropped_labels` instead of silently restoring slot 3 so validation rejects loudly.
        let dangling = apply_selected_slots_and_renumber(
            &prompt,
            "<Picture 1> uses <Picture 2>, <Picture 3>, and <Picture 4>.",
            Some(&[1, 2, 4]),
        );
        assert_eq!(dangling.selected_slots, Some(vec![1, 2, 4]));
        assert_eq!(dangling.cited_dropped_labels, vec!["<Picture 3>"]);

        // Video plate at slot 1 (empty label) + mixed standalone `<Sophia>` image:
        // dropping Alice body (slot 4, `<Picture 3>`) renumbers Bob (`<Picture 4>` -> `<Picture 3>`)
        // while keeping `<Sophia>` and `<Picture 2>` untouched.
        let video_edit = CanonicalPrompt {
            prompt: "Edit guide plate with <Sophia>, <Picture 2>, <Picture 3>, <Picture 4>".into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "video".into(),
                    label: String::new(),
                    asset: "sha256:vid".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Sophia>".into(),
                    asset: "sha256:sophia".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:alice_face".into(),
                    description: None,
                    character_group: Some("alice:default".into()),
                    sheet_kind: Some("face".into()),
                    pinned: false,
                },
                CanonicalMedia {
                    slot: 4,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:alice_body".into(),
                    description: None,
                    character_group: Some("alice:default".into()),
                    sheet_kind: Some("body".into()),
                    pinned: false,
                },
                CanonicalMedia {
                    slot: 5,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 4>".into(),
                    asset: "sha256:bob".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
            ],
            negative_prompt: None,
            edit_mode: Some("character_swap".into()),
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        };
        let vid_out = apply_selected_slots_and_renumber(
            &video_edit,
            "subject_definitions:\n<Subject 1> from <Picture 2>\n<Sophia> beside <Picture 4>.",
            Some(&[1, 2, 3, 5]),
        );
        assert_eq!(vid_out.selected_slots, Some(vec![1, 2, 3, 5]));
        assert_eq!(
            vid_out.prompt,
            "subject_definitions:\n<Subject 1> from <Picture 2>\n<Sophia> beside <Picture 3>."
        );
    }
}
