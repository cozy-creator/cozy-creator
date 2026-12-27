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
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::json;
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

/// Fallback Markdown prompting guide used when neither the caller nor the target model supplies one.
pub const DEFAULT_FALLBACK_GUIDE: &str = "\
You write and format prompts for generative image and video models.\n\
Given a JSON request with `prompt` and optional ordered `media` slots (plus attached images in slot order 1..N):\n\
- When `media` is empty (text-to-image / text-to-video): if the user's draft is brief, expand concrete, visually helpful details (framing, lighting, atmosphere, textures, and natural environment) that fulfill the user's premise, while strictly preserving any explicit medium/style, restraint words (`minimalist`, `empty`, `clean`), and exact quoted text (never drifting stylized art into photorealism or adding clutter to minimalist scenes).\n\
- When `media` is non-empty (image editing / multi-reference): stay strictly grounded in what is visible in the attached media plus only the changes the user requested, preserving every `media[].label` verbatim without dropping any attached media or inventing unrequested props, outfits, or text.\n\
Output ONLY the final prompt text with no headings, markdown fences, or commentary.";

/// What a rewriter that isn't Cozy's is sent as its guide: `package`'s, or the one for any, and the content rule.
pub fn guide_for_others(package: &str, interface: Option<&Interface>) -> String {
    let guide = resolve_prompt_guide(package, interface).unwrap_or_else(|| DEFAULT_FALLBACK_GUIDE.to_owned());
    format!("{}\n\n{}", guide.trim_end(), cozy_plugin_spec::content_rule::FOR_REWRITERS)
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
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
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
}
